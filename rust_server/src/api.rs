use crate::loader::ModelConfig;
use crate::scheduler::{encode_fallback_or, GenerationRequest, Scheduler};
use crate::tokenizer::LlMTokenizer;
use axum::{
    extract::State,
    http::StatusCode,
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

#[derive(Clone)]
pub struct AppState {
    scheduler: Scheduler,
    config: Arc<ModelConfig>,
    tokenizer: Option<Arc<LlMTokenizer>>,
}

impl AppState {
    pub fn new(scheduler: Scheduler, config: ModelConfig) -> Self {
        let tokenizer = scheduler.tokenizer();
        Self {
            scheduler,
            config: Arc::new(config),
            tokenizer,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub prompt: Option<String>,
    pub messages: Option<Vec<ChatMessage>>,
    pub max_tokens: Option<i32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub stream: Option<bool>,
    pub seed: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: Option<String>,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    pub code: u16,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: i32,
    pub text: String,
    pub finish_reason: String,
}

fn error(status: StatusCode, message: impl Into<String>) -> (StatusCode, Json<ErrorResponse>) {
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: message.into(),
                code: status.as_u16(),
            },
        }),
    )
}

fn prompt_text(request: &CompletionRequest) -> Option<String> {
    if let Some(prompt) = &request.prompt {
        return Some(prompt.clone());
    }
    request.messages.as_ref().map(|messages| {
        messages
            .iter()
            .map(|message| {
                let role = message.role.as_deref().unwrap_or("user");
                format!("{role}: {}", message.content)
            })
            .collect::<Vec<_>>()
            .join("\n")
    })
}

pub async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "active_kv_slots": 0,
        "gpu_available": state.scheduler.gpu_available(),
        "model": {
            "vocab_size": state.config.vocab_size,
            "hidden_size": state.config.hidden_size,
            "num_hidden_layers": state.config.num_hidden_layers,
            "num_attention_heads": state.config.num_attention_heads,
            "num_key_value_heads": state.config.num_key_value_heads
        }
    }))
}

pub async fn root() -> impl IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SakLLM</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 720px; margin: 48px auto; padding: 0 20px; background: #111827; color: #f9fafb; }
    a { color: #93c5fd; }
    code { background: #1f2937; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <h1>SakLLM is running</h1>
  <p>The inference server is ready.</p>
  <ul>
    <li><a href="/health">Health status</a></li>
    <li><code>POST /v1/completions</code></li>
    <li><code>POST /v1/chat/completions</code></li>
  </ul>
</body>
</html>"#,
    )
}

struct CancellationGuard {
    cancelled: Arc<AtomicBool>,
}

impl Drop for CancellationGuard {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

async fn submit(
    state: &AppState,
    request: CompletionRequest,
) -> Result<(Vec<u32>, String, usize), (StatusCode, Json<ErrorResponse>)> {
    let text = prompt_text(&request).ok_or_else(|| {
        error(StatusCode::BAD_REQUEST, "missing prompt or messages")
    })?;
    let prompt_ids = encode_fallback_or(
        state.tokenizer.as_deref(),
        &text,
    )
    .map_err(|error_value| error(StatusCode::BAD_REQUEST, error_value.to_string()))?;

    let cancelled = Arc::new(AtomicBool::new(false));
    let (result_tx, result_rx) = oneshot::channel();
    let (token_tx, mut token_rx) = mpsc::channel::<String>(128);
    let generation = GenerationRequest {
        prompt_ids: prompt_ids.clone(),
        max_tokens: request.max_tokens.unwrap_or(32).clamp(1, 4096),
        temperature: request.temperature.unwrap_or(1.0).clamp(0.0, 10.0),
        top_p: request.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        top_k: request.top_k.unwrap_or(40).max(0),
        seed: request.seed.unwrap_or(0),
        cancelled: Arc::clone(&cancelled),
        result_tx,
        token_tx: if request.stream.unwrap_or(false) { Some(token_tx) } else { None },
    };

    state.scheduler.try_submit(generation).map_err(|submit_error| {
        error(StatusCode::TOO_MANY_REQUESTS, submit_error.to_string())
    })?;

    let generated = result_rx.await.map_err(|_| {
        error(StatusCode::INTERNAL_SERVER_ERROR, "generation worker stopped")
    })?
    .map_err(|generation_error| error(StatusCode::INTERNAL_SERVER_ERROR, generation_error.to_string()))?;

    if request.stream.unwrap_or(false) {
        while token_rx.recv().await.is_some() {}
    }
    Ok((generated, text, prompt_ids.len()))
}

pub async fn completions(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Response {
    if request.stream.unwrap_or(false) {
        return stream_completion(state, request).await;
    }
    match submit(&state, request).await {
        Ok((generated, _, prompt_tokens)) => {
            let text = if let Some(tokenizer) = &state.tokenizer {
                let ids = generated.to_vec();
                tokenizer.decode(&ids).unwrap_or_default()
            } else {
                generated.iter().map(|id| char::from_u32(*id).unwrap_or('\u{fffd}')).collect()
            };
            Json(CompletionResponse {
                id: format!("cmpl-{}", std::process::id()),
                object: "text_completion".to_string(),
                model: "sakllm".to_string(),
                choices: vec![CompletionChoice {
                    index: 0,
                    text,
                    finish_reason: "stop".to_string(),
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens: generated.len(),
                    total_tokens: prompt_tokens + generated.len(),
                },
            })
            .into_response()
        }
        Err((status, body)) => (status, body).into_response(),
    }
}

async fn stream_completion(state: AppState, request: CompletionRequest) -> Response {
    let text = match prompt_text(&request) {
        Some(text) => text,
        None => return error(StatusCode::BAD_REQUEST, "missing prompt or messages").into_response(),
    };
    let prompt_ids = match encode_fallback_or(state.tokenizer.as_deref(), &text) {
        Ok(ids) => ids,
        Err(error_value) => return error(StatusCode::BAD_REQUEST, error_value.to_string()).into_response(),
    };

    let cancelled = Arc::new(AtomicBool::new(false));
    let (result_tx, _result_rx) = oneshot::channel();
    let (token_tx, mut token_rx) = mpsc::channel::<String>(128);
    let generation = GenerationRequest {
        prompt_ids,
        max_tokens: request.max_tokens.unwrap_or(32).clamp(1, 4096),
        temperature: request.temperature.unwrap_or(1.0).clamp(0.0, 10.0),
        top_p: request.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        top_k: request.top_k.unwrap_or(40).max(0),
        seed: request.seed.unwrap_or(0),
        cancelled: Arc::clone(&cancelled),
        result_tx,
        token_tx: Some(token_tx),
    };
    if let Err(submit_error) = state.scheduler.try_submit(generation) {
        return error(StatusCode::TOO_MANY_REQUESTS, submit_error.to_string()).into_response();
    }

    let guard = CancellationGuard {
        cancelled: Arc::clone(&cancelled),
    };
    let stream = async_stream::stream! {
        let _guard = guard;
        while let Some(chunk) = token_rx.recv().await {
            let payload = serde_json::json!({
                "choices": [{"delta": {"content": chunk}, "index": 0}]
            });
            yield Ok::<Event, Infallible>(Event::default().data(payload.to_string()));
        }
        yield Ok(Event::default().data("[DONE]"));
    };
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(request): Json<CompletionRequest>,
) -> Response {
    completions(State(state), Json(request)).await
}
