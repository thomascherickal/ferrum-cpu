use super::*;

/// Pure core of [`llama_dir`]: `explicit` is `$FERRUM_LLAMA_BIN`, `home` is `$HOME`.
pub(in super::super) fn find_llama(
    explicit: Option<&str>,
    home: Option<&str>,
) -> Result<PathBuf, String> {
    let mut cands: Vec<PathBuf> = explicit.map(PathBuf::from).into_iter().collect();
    cands.extend(home.map(|h| Path::new(h).join(".local/opt/llama.cpp-b11521")));
    cands
        .into_iter()
        .find(|d| d.join("llama-completion").is_file() && d.join("llama-tokenize").is_file())
        .ok_or_else(|| {
            "llama.cpp not found ($FERRUM_LLAMA_BIN, ~/.local/opt/llama.cpp-b11521)".into()
        })
}

/// `Some(dir)` when llama.cpp is available; otherwise skip (print + `None`), or panic under
/// `FERRUM_REQUIRE_RUNTIMES=1`.
pub(in super::super) fn llama_dir() -> Option<PathBuf> {
    skip_or_fail(
        find_llama(
            std::env::var("FERRUM_LLAMA_BIN").ok().as_deref(),
            std::env::var("HOME").ok().as_deref(),
        ),
        std::env::var("FERRUM_REQUIRE_RUNTIMES").ok().as_deref() == Some("1"),
    )
}

pub(in super::super) fn skip_or_fail<T>(tool: Result<T, String>, require: bool) -> Option<T> {
    match tool {
        Ok(t) => Some(t),
        Err(e) if require => panic!("FERRUM_REQUIRE_RUNTIMES=1 but a runtime is missing: {e}"),
        Err(e) => {
            eprintln!("skip: {e}");
            None
        }
    }
}

pub(in super::super) fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_compat_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(in super::super) fn greedy() -> SamplingParams {
    SamplingParams::with_temperature(0.0)
}

pub(in super::super) static TINY_MODEL_BYTES: OnceLock<Vec<u8>> = OnceLock::new();

/// The tiny reference config trained on a repetitive story so its distribution is peaked.
pub(in super::super) fn tiny_model() -> GenerativeSLM {
    let bytes = TINY_MODEL_BYTES.get_or_init(|| {
        let story =
            "The cat sat on the mat. It's 2024, isn't it?  Yes!\n<|endoftext|>\n".repeat(30);
        let cfg = TransformerConfig {
            context_len: 32,
            embed_dim: 32,
            num_heads: 4,
            num_blocks: 1,
            hidden_dim: 64,
            vocab_size: 320,
            weight_tying: true,
            epochs: 12,
            lr: 0.02,
            batch_size: 8,
            ..TransformerConfig::default()
        };
        GenerativeSLM::train_transformer_config(&story, &cfg, &mut Rng::new(11), |_, _| {})
            .unwrap()
            .to_bytes()
            .unwrap()
    });
    GenerativeSLM::from_bytes(bytes).unwrap()
}
