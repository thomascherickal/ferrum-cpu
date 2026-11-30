use super::*;

#[test]
fn reads_facts_from_a_real_ferrum_model_and_a_real_llama_gguf() {
    let dir = Dir::new("facts");
    let slm = slm_facts(&tiny_slm(&dir)).expect("ferrum gguf facts");
    assert!(slm.params > 5_000 && slm.matmul_params < slm.params);
    assert_eq!(slm.vocab, 300);
    assert!(slm.file_bytes > 0);

    let llama = dir.path("llama.gguf");
    std::fs::write(&llama, test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();
    let g = gguf_facts(&llama).expect("llama facts");
    assert_eq!(
        (g.n_layers, g.context_len, g.embed_params),
        (2, 128, 8 * 32)
    );
    assert!(g.has_output_head && g.params > g.embed_params);

    // Unusable paths give no facts instead of an error.
    for bad in ["", "/no/such/file.gguf", "/dev/null", "/proc/cpuinfo"] {
        assert!(
            slm_facts(bad).is_none() && gguf_facts(bad).is_none(),
            "{bad:?}"
        );
    }
    let not_gguf = dir.path("x.gguf");
    std::fs::write(&not_gguf, b"not a gguf").unwrap();
    assert!(gguf_facts(&not_gguf).is_none());
}
