use axum::body::Body;
use axum::http::{Request, StatusCode};
use ferrum_core::{GenerativeSLM, Rng, TransformerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use slm_server::{app, Limits};
use tower::ServiceExt;

fn train(corpus: &str, vocab_size: usize, embed_dim: usize) -> GenerativeSLM {
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: embed_dim * 2,
        epochs: 2,
        vocab_size,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(corpus, &cfg, &mut Rng::new(3), |_, _| {}).unwrap()
}

/// Model-file bytes of the BPE test model.
fn tiny_bytes() -> Vec<u8> {
    let corpus = "the cat sat on the mat. the dog sat on the log. ".repeat(20);
    train(&corpus, 270, 16).to_bytes_quantized().unwrap()
}

/// The model exactly as the server loads it (from the quantized bytes).
fn reference() -> GenerativeSLM {
    GenerativeSLM::from_bytes(&tiny_bytes()).unwrap()
}

fn router() -> axum::Router {
    router_with(Limits::default())
}

fn router_with(limits: Limits) -> axum::Router {
    app(tiny_bytes(), limits).unwrap().0
}

/// Char-level model (no BPE): unknown characters are a model error.
fn char_router() -> axum::Router {
    let m = train(&"abcabc abc\n".repeat(30), 0, 8);
    app(m.to_bytes_quantized().unwrap(), Limits::default())
        .unwrap()
        .0
}

async fn send(r: &axum::Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = r.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v = serde_json::from_slice(&bytes)
        .unwrap_or(Value::String(String::from_utf8_lossy(&bytes).into()));
    (status, v)
}

async fn call(
    r: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    let req = match body {
        Some(b) => req.body(Body::from(b.to_string())).unwrap(),
        None => req.body(Body::empty()).unwrap(),
    };
    send(r, req).await
}

async fn post(r: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    call(r, "POST", uri, Some(body)).await
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
