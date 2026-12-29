//! The HTTP side: `POST /v1/systemone` and the health routes, as the server
//! this replaces answers them, and beside them a batch route, a token count
//! and what the server takes (`/v1/systemone/batch`, `/v1/tokens`,
//! `/v1/capabilities`).

use crate::engine::{Engine, Refusal};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn reply(status: u16, body: &Value) -> Response {
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, [(header::CONTENT_TYPE, "application/json; charset=utf-8")], body.to_string()).into_response()
}

/// Set when the handler's future is dropped: the caller hung up or timed out.
struct Abandoned(Arc<AtomicBool>);
impl Drop for Abandoned {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Parse a JSON body and run `work` on it off the async threads; a request
/// that nobody is waiting for is dropped: before it reaches the device if it
/// is still queued, between device calls if it is running.
async fn run(engine: Arc<Engine>, body: Bytes, work: fn(&Engine, &Value, &Arc<AtomicBool>) -> Result<Value, Refusal>) -> Response {
    let parsed: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return reply(400, &Refusal::Invalid(format!("the request body is not JSON: {e}")).body()),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = Abandoned(cancel.clone());
    let result = tokio::task::spawn_blocking(move || work(&engine, &parsed, &cancel)).await;
    match result {
        Ok(Ok(v)) => reply(200, &v),
        Ok(Err(e)) => {
            if let Refusal::Failed(err) = &e {
                eprintln!("gds: request failed: {err:#}");
            }
            reply(e.status(), &e.body())
        }
        Err(e) => reply(500, &Refusal::Failed(anyhow::anyhow!("worker: {e}")).body()),
    }
}

async fn systemone(State(engine): State<Arc<Engine>>, body: Bytes) -> Response {
    run(engine, body, |e, v, c| e.decide_while(v, c)).await
}

async fn batch(State(engine): State<Arc<Engine>>, body: Bytes) -> Response {
    run(engine, body, |e, v, c| e.batch(v, Some(c))).await
}

async fn tokens(State(engine): State<Arc<Engine>>, body: Bytes) -> Response {
    run(engine, body, |e, v, _| e.tokens(v)).await
}

async fn capabilities(State(engine): State<Arc<Engine>>) -> Response {
    reply(200, &engine.capabilities())
}

async fn health() -> Response {
    reply(200, &json!({"status": "ok"}))
}

async fn models(State(engine): State<Arc<Engine>>) -> Response {
    reply(200, &json!({"object": "list", "data": [{"id": engine.model_name, "object": "model"}]}))
}

async fn not_found() -> Response {
    reply(404, &json!({"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}}))
}

pub fn router(engine: Arc<Engine>) -> Router {
    Router::new()
        .route("/v1/systemone", post(systemone))
        .route("/v1/systemone/batch", post(batch))
        .route("/v1/tokens", post(tokens))
        .route("/v1/capabilities", get(capabilities))
        .route("/health", get(health))
        .route("/healthz", get(health))
        .route("/v1/models", get(models))
        .fallback(not_found)
        .layer(axum::extract::DefaultBodyLimit::max(64 << 20))
        .with_state(engine)
}

pub async fn serve(engine: Arc<Engine>, listen: &str) -> anyhow::Result<()> {
    let listener = tokio::net::TcpListener::bind(listen).await?;
    eprintln!("gds: listening on {}", listener.local_addr()?);
    axum::serve(listener, router(engine))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
