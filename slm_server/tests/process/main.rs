//! The real `ferrum-serve` binary: usage and exit codes, serving over TCP, and
//! graceful shutdown on SIGINT (what `main.rs` wires up).

#[path = "../common/mod.rs"]
mod common;

use common::{assert_graceful, http, http_with, sigint_and_wait, spawn, spawn_env, BIN};
use ferrum_core::{GenerativeSLM, Rng, TransformerConfig};
use std::path::PathBuf;
use std::process::{Command, Output};

fn model_file(name: &str) -> PathBuf {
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
    let p = std::env::temp_dir().join(format!("ferrum-serve-proc-{}-{name}", std::process::id()));
    std::fs::write(&p, m.to_bytes_quantized().unwrap()).unwrap();
    p
}

fn run(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .env_remove("FERRUM_TOKEN")
        .output()
        .unwrap()
}

/// Next stderr line (the auth line follows the listening line).
fn next_line(err: &mut impl std::io::BufRead) -> String {
    let mut l = String::new();
    err.read_line(&mut l).unwrap();
    l
}

const LL: &str = r#"{"requests":[{"context":"abc","continuation":" abc"}]}"#;

fn check_token_gate(addr: &str, token: &str) {
    let bearer = format!("Bearer {token}");
    // /health stays open; everything else, including unknown routes, needs the token.
    assert_eq!(http(addr, "GET", "/health", "").0, 200);
    for (m, path) in [
        ("GET", "/v1/info"),
        ("POST", "/v1/loglikelihood"),
        ("GET", "/nope"),
    ] {
        let (s, head, body) = http_with(addr, m, path, LL, &[]);
        assert_eq!(s, 401, "{m} {path}");
        assert_eq!(body, r#"{"error":"missing or invalid bearer token"}"#);
        assert!(
            head.to_ascii_lowercase()
                .contains("www-authenticate: bearer"),
            "{head}"
        );
    }
    let wrong = http_with(
        addr,
        "POST",
        "/v1/loglikelihood",
        LL,
        &[("authorization", "Bearer nope")],
    );
    assert_eq!(wrong.0, 401);
    let (s, _, body) = http_with(
        addr,
        "POST",
        "/v1/loglikelihood",
        LL,
        &[("authorization", &bearer)],
    );
    assert_eq!(s, 200, "{body}");
    assert!(body.contains("logprob"), "{body}");
    assert_eq!(
        http_with(addr, "GET", "/v1/info", "", &[("authorization", &bearer)]).0,
        200
    );
}

mod part_a;
mod part_b;
