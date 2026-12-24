use super::*;

#[test]
fn only_ferrum_gpt2_models_are_accepted_and_the_refusal_comes_before_any_tool() {
    let d = tmp("refuse");
    let marker = d.join("ran");
    let ollama_bin = fake(&d, "ollama", &format!("touch {}", s(&marker)));
    let lms_bin = fake(&d, "lms", &format!("touch {}", s(&marker)));
    let llama = header_gguf(&d, "llama.gguf", "llama", 64);
    let plain = header_gguf(&d, "plain.gguf", "ferrum", 64);
    for (model, want) in [
        (&llama, "Modelfile by hand (Manual 9.5)"),
        (&plain, "retrain with a BPE vocabulary"),
    ] {
        for p in [ollama(model, &ollama_bin), lmstudio(model, &lms_bin)] {
            let e = do_preview(&p).unwrap_err();
            assert!(e.contains(want), "{e}");
            let e = do_export(&p, &|| false).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }
    assert!(!marker.exists(), "a refused model never starts a tool");

    // Real models: a byte-level BPE model is a gpt2 GGUF and passes, a character-level one does not.
    let cfg = |vocab_size| TransformerConfig {
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        vocab_size,
        epochs: 1,
        batch_size: 8,
        lr: 0.01,
        ..TransformerConfig::default()
    };
    let text = "the quick brown fox jumps over the lazy dog. ".repeat(40);
    for (vocab, ok) in [(300, true), (0, false)] {
        let slm = GenerativeSLM::train_transformer_config_threaded(
            &text,
            &cfg(vocab),
            1,
            &mut Rng::new(1),
            |_, _| {},
        )
        .unwrap();
        let path = d.join(format!("real{vocab}.gguf"));
        slm.save(&s(&path)).unwrap();
        let r = do_preview(&ollama(&path, &ollama_bin));
        if ok {
            let r = r.unwrap();
            assert!(r.modelfile.unwrap().contains("PARAMETER num_ctx 16"));
        } else {
            assert!(r.unwrap_err().contains("not runnable in llama.cpp"));
        }
    }
    assert!(!marker.exists());
    let _ = std::fs::remove_dir_all(d);
}
