use crate::ffi::{KvSession, LlmEngine};
use crate::tokenizer::LlMTokenizer;
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

pub struct GenerationRequest {
    pub prompt_ids: Vec<u32>,
    pub max_tokens: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
    pub cancelled: Arc<AtomicBool>,
    pub result_tx: oneshot::Sender<Result<Vec<u32>>>,
    pub token_tx: Option<mpsc::Sender<String>>,
}

#[derive(Clone)]
pub struct Scheduler {
    tokenizer: Option<Arc<LlMTokenizer>>,
    queue_tx: mpsc::Sender<GenerationRequest>,
    gpu_available: bool,
}

impl Scheduler {
    pub fn tokenizer(&self) -> Option<Arc<LlMTokenizer>> {
        self.tokenizer.clone()
    }

    pub fn gpu_available(&self) -> bool {
        self.gpu_available
    }

    pub fn new(
        engine: Arc<LlmEngine>,
        tokenizer: Option<LlMTokenizer>,
        queue_capacity: usize,
    ) -> Result<Self> {
        let gpu_available = engine.gpu_available()?;
        let (queue_tx, mut queue_rx) = mpsc::channel(queue_capacity);
        let engine_worker = Arc::clone(&engine);
        let tokenizer_arc = tokenizer.map(Arc::new);
        let tokenizer_worker = tokenizer_arc.clone();
        tokio::spawn(async move {
            while let Some(request) = queue_rx.recv().await {
                let engine_worker = Arc::clone(&engine_worker);
                let tokenizer_worker = tokenizer_worker.clone();
                tokio::task::spawn_blocking(move || {
                    run_generation(engine_worker, tokenizer_worker, request)
                });
            }
        });
        Ok(Self {
            tokenizer: tokenizer_arc,
            queue_tx,
            gpu_available,
        })
    }

    pub fn try_submit(&self, request: GenerationRequest) -> Result<()> {
        self.queue_tx
            .try_send(request)
            .context("inference queue is full")
    }
}

fn fallback_encode(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn run_generation(
    engine: Arc<LlmEngine>,
    tokenizer: Option<Arc<LlMTokenizer>>,
    request: GenerationRequest,
) {
    let result = generate(&engine, tokenizer.as_deref(), &request);
    let _ = request.result_tx.send(result);
}

fn generate(
    engine: &LlmEngine,
    tokenizer: Option<&LlMTokenizer>,
    request: &GenerationRequest,
) -> Result<Vec<u32>> {
    let session = KvSession::allocate(engine)?;
    let mut logits = vec![0.0f32; engine.vocab_size()];
    let mut generated = Vec::new();
    let mut all_ids = request.prompt_ids.clone();

    if all_ids.is_empty() {
        anyhow::bail!("prompt must contain at least one token");
    }

    for (pos, &token_id) in all_ids.iter().enumerate() {
        if request.cancelled.load(Ordering::Relaxed) {
            anyhow::bail!("request cancelled");
        }
        engine.forward_step(&session, i32::try_from(token_id).unwrap_or(i32::MAX),
                            i32::try_from(pos).unwrap_or(i32::MAX), &mut logits)?;
    }

    let mut prompt_display = if let Some(tokenizer) = tokenizer {
        tokenizer.decode(&all_ids).unwrap_or_default()
    } else {
        String::new()
    };

    for step in 0..request.max_tokens.max(0) as usize {
        if request.cancelled.load(Ordering::Relaxed) {
            anyhow::bail!("request cancelled");
        }
        let token = engine.sample(
            &logits,
            request.temperature,
            request.top_k,
            request.top_p,
            request.seed.wrapping_add(step as u64),
        )?;
        let token = u32::try_from(token).unwrap_or_default();
        generated.push(token);
        all_ids.push(token);

        if let Some(tokenizer) = tokenizer {
            let decoded = tokenizer.decode(&all_ids)?;
            let new_text = decoded.strip_prefix(&prompt_display).unwrap_or(&decoded);
            if !new_text.is_empty() {
                if let Some(tx) = &request.token_tx {
                    let _ = tx.blocking_send(new_text.to_string());
                }
            }
            prompt_display = decoded;
        } else {
            let text = String::from_utf8_lossy(&[token as u8]).to_string();
            if let Some(tx) = &request.token_tx {
                let _ = tx.blocking_send(text);
            }
        }

        if request.cancelled.load(Ordering::Relaxed) {
            anyhow::bail!("request cancelled");
        }
        engine.forward_step(&session, token as i32, i32::try_from(all_ids.len() - 1).unwrap_or(i32::MAX),
                            &mut logits)?;
        if tokenizer.is_none() && token == 0 {
            break;
        }
    }
    Ok(generated)
}

pub fn encode_fallback_or(
    tokenizer: Option<&LlMTokenizer>,
    text: &str,
) -> Result<Vec<u32>> {
    if let Some(tokenizer) = tokenizer {
        tokenizer.encode(text)
    } else {
        Ok(fallback_encode(text))
    }
}
