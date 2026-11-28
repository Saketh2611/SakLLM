#[allow(dead_code)]
mod ffi;
mod loader;
mod tokenizer;
mod scheduler;
mod api;

use anyhow::{Context, Result};
use axum::{routing::{get, post}, Router};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug)]
struct Cli {
    model_dir: PathBuf,
    host: String,
    port: u16,
}

impl Cli {
    fn parse() -> Result<Self> {
        let mut model_dir = PathBuf::from("./models/tiny-llama");
        let mut host = "127.0.0.1".to_string();
        let mut port = 3000;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--model-dir" => model_dir = PathBuf::from(
                    args.next().context("--model-dir requires a path")?,
                ),
                "--host" => host = args.next().context("--host requires a value")?,
                "--port" => port = args.next()
                    .context("--port requires a value")?
                    .parse()
                    .context("invalid --port")?,
                "--help" | "-h" => {
                    println!("Usage: llm_server --model-dir <path> --host <host> --port <port>");
                    std::process::exit(0);
                }
                unknown => anyhow::bail!("unknown argument: {unknown}"),
            }
        }
        Ok(Self { model_dir, host, port })
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .finish(),
    )
    .context("failed to initialize tracing")?;

    let cli = Cli::parse()?;
    if !cli.model_dir.is_dir() {
        anyhow::bail!(
            "model directory not found: {}. Generate it with `python scripts/export_test_weights.py`",
            cli.model_dir.display()
        );
    }
    let config_path = cli.model_dir.join("config.json");
    if !config_path.is_file() {
        anyhow::bail!(
            "missing {}. Generate it with `python scripts/export_test_weights.py`",
            config_path.display()
        );
    }
    let (engine, config) = loader::load_engine(&cli.model_dir)?;
    let tokenizer_path = cli.model_dir.join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        Some(tokenizer::LlMTokenizer::from_file(&tokenizer_path)?)
    } else {
        tracing::warn!("tokenizer.json not found; requests will use byte-text fallback");
        None
    };
    let engine = Arc::new(engine);
    let scheduler = scheduler::Scheduler::new(engine, tokenizer, 32)?;
    let state = api::AppState::new(scheduler, config);

    let app = Router::new()
        .route("/", get(api::root))
        .route("/health", get(api::health))
        .route("/v1/completions", post(api::completions))
        .route("/v1/chat/completions", post(api::chat_completions))
        .with_state(state);

    let address = format!("{}:{}", cli.host, cli.port);
    let listener = tokio::net::TcpListener::bind(&address)
        .await
        .with_context(|| format!("failed to listen on {address}"))?;
    tracing::info!("SakLLM listening on {address}");
    axum::serve(listener, app).await.context("HTTP server stopped")
}
