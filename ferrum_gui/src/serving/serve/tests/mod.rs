use super::*;
use crate::ipc_tests::{app, call, collect, msg, tmp, wait_for};
use ferrum_core::{GenerativeSLM, Rng, TransformerConfig};
use serde_json::{json, Value};
use std::io::{Read, Write};
use tauri::Manager;

fn form(model: &str) -> ServeParams {
    serde_json::from_value(json!({
        "modelPath": model, "host": "127.0.0.1", "port": 0, "maxBatch": 64, "maxChars": 65536,
        "maxBody": 8388608, "maxTokens": 4096
    }))
    .unwrap()
}

fn tiny_model_file(dir: &std::path::Path) -> String {
    let cfg = TransformerConfig {
        context_len: 8,
        embed_dim: 8,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 16,
        epochs: 1,
        vocab_size: 0,
        ..TransformerConfig::default()
    };
    let m = GenerativeSLM::train_transformer_config(
        &"abc ".repeat(40),
        &cfg,
        &mut Rng::new(1),
        |_, _| {},
    )
    .unwrap();
    let p = dir.join("tiny.gguf");
    std::fs::write(&p, m.to_bytes_quantized().unwrap()).unwrap();
    p.to_string_lossy().into_owned()
}

/// One HTTP/1.1 request over a real socket: (status, body).
fn http(
    url: &str,
    method: &str,
    path: &str,
    auth: Option<&str>,
    body: Option<&str>,
) -> (u16, String) {
    let addr = url.strip_prefix("http://").unwrap();
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let auth = auth.map_or(String::new(), |a| format!("Authorization: {a}\r\n"));
    let body = body.unwrap_or("");
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let (head, body) = out.split_once("\r\n\r\n").unwrap();
    (
        head.split(' ').nth(1).unwrap().parse().unwrap(),
        body.to_string(),
    )
}

fn start_body(model: &str, token: Option<&str>) -> Value {
    json!({"params": {
        "modelPath": model, "host": "127.0.0.1", "port": 0, "maxBatch": 64, "maxChars": 65536,
        "maxBody": 8388608, "maxTokens": 4096, "token": token
    }})
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
