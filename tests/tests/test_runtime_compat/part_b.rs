use super::*;

#[test]
fn reference_507k_config_loads_and_generates_in_llama_cpp() {
    let Some(dir) = llama_dir() else { return };
    // Pseudo-random words give a vocabulary rich enough for 1024 BPE tokens.
    let mut x = 12345u64;
    let mut words = Vec::new();
    for _ in 0..4000 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let len = 2 + (x >> 60) as usize % 6;
        let w: String = (0..len)
            .map(|i| (b'a' + ((x >> (8 + 5 * i)) % 26) as u8) as char)
            .collect();
        words.push(w);
    }
    let corpus = words.join(" ");
    let cfg = TransformerConfig {
        context_len: 128,
        embed_dim: 96,
        num_heads: 4,
        num_blocks: 3,
        hidden_dim: 320,
        vocab_size: 1024,
        max_tokens: 128,
        batch_size: 1,
        ..TransformerConfig::default()
    };
    let slm = GenerativeSLM::train_transformer_config(&corpus, &cfg, &mut Rng::new(2), |_, _| {})
        .unwrap();
    assert_eq!(slm.model.num_params(), 507_552);
    let work = tmp("ref");
    let f = work.join("ref.gguf");
    std::fs::write(&f, slm.to_bytes_quantized().unwrap()).unwrap();
    assert!(!llama_complete(&dir, &f, "abc", 8).trim().is_empty());
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn find_llama_prefers_explicit_dir_then_home() {
    let d = tmp("find");
    assert!(find_llama(Some(d.to_str().unwrap()), None).is_err());
    for n in ["llama-completion", "llama-tokenize"] {
        std::fs::write(d.join(n), b"").unwrap();
    }
    assert_eq!(find_llama(Some(d.to_str().unwrap()), None).unwrap(), d);
    let home = tmp("home");
    let opt = home.join(".local/opt/llama.cpp-b11521");
    std::fs::create_dir_all(&opt).unwrap();
    for n in ["llama-completion", "llama-tokenize"] {
        std::fs::write(opt.join(n), b"").unwrap();
    }
    assert_eq!(find_llama(None, Some(home.to_str().unwrap())).unwrap(), opt);
    assert!(find_llama(None, None)
        .unwrap_err()
        .contains("llama.cpp not found"));
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn require_runtimes_turns_skip_into_failure() {
    assert_eq!(skip_or_fail(Ok(5), true), Some(5));
    assert_eq!(skip_or_fail::<u8>(Err("x".into()), false), None);
    let r = std::panic::catch_unwind(|| skip_or_fail::<u8>(Err("no llama".into()), true));
    assert!(
        r.is_err(),
        "a missing tool must fail under FERRUM_REQUIRE_RUNTIMES=1"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn verify_script_usage_and_missing_tool_semantics() {
    let work = tmp("script");
    let model = work.join("m.gguf");
    std::fs::write(&model, b"GGUF").unwrap();
    // No model argument / a missing file: usage error (2).
    let (code, text) = run_script(&work, &[], &[]);
    assert_eq!(code, 2, "{text}");
    assert!(text.contains("usage:"), "{text}");
    let (code, _) = run_script(&work, &[&work.join("nope.gguf")], &[]);
    assert_eq!(code, 2);
    // llama.cpp missing: a skip normally ...
    let (code, text) = run_script(&work, &[&model], &[]);
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("SKIP llama.cpp"), "{text}");
    // ... and a failure under FERRUM_REQUIRE_RUNTIMES=1.
    let (code, text) = run_script(&work, &[&model], &[("FERRUM_REQUIRE_RUNTIMES", "1")]);
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("FAIL llama.cpp") && text.contains("not found"),
        "{text}"
    );
    let _ = std::fs::remove_dir_all(&work);
}
