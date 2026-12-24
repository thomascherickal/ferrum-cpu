use super::*;

#[test]
fn prefix_bos_follows_add_bos_token_with_llama_cpp_defaults() {
    let toks = ["<s>", "a", "b", "\u{2581}"];
    let build = |model: &str, flag: Option<bool>| {
        let mut kvs = Vec::new();
        kv_str(&mut kvs, "tokenizer.ggml.model", model);
        kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
        kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 0);
        let mut n = 3;
        if let Some(f) = flag {
            kv_bool(&mut kvs, "tokenizer.ggml.add_bos_token", f);
            n += 1;
        }
        GgufTokenizer::from_gguf(&tok_gguf(&kvs, n)).unwrap()
    };
    // BPE: no BOS unless asked; SPM: BOS unless disabled
    assert_eq!(build("gpt2", None).prefix_bos(), None);
    assert_eq!(build("gpt2", Some(false)).prefix_bos(), None);
    assert_eq!(build("gpt2", Some(true)).prefix_bos(), Some(0));
    assert_eq!(build("llama", None).prefix_bos(), Some(0));
    assert_eq!(build("llama", Some(false)).prefix_bos(), None);
    // llama-3 style BPE pre-tokenizers default to adding BOS
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
    kv_str(&mut kvs, "tokenizer.ggml.pre", "llama-bpe");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 0);
    let tk = GgufTokenizer::from_gguf(&tok_gguf(&kvs, 4)).unwrap();
    assert_eq!(tk.prefix_bos(), Some(0));
    // bos() itself is unchanged
    assert_eq!(build("gpt2", Some(false)).bos(), Some(0));
}

#[test]
fn spm_decode_handles_space_marker_and_byte_fallback() {
    let toks = ["<unk>", "\u{2581}hi", "\u{2581}", "<0x41>"]; // ▁hi, ▁, byte 'A'
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "llama");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    kv_u32(&mut kvs, "tokenizer.ggml.eos_token_id", 0);
    let g = tok_gguf(&kvs, 3);

    let tk = GgufTokenizer::from_gguf(&g).unwrap();
    assert_eq!(tk.model(), TokModel::Spm);
    // ▁hi → "hi" (leading dummy space stripped).
    assert_eq!(tk.decode(&[1]), "hi");
    // <0x41> → 'A'.
    assert_eq!(tk.decode(&[3]), "A");
    assert_eq!(tk.eos(), Some(0));
}

#[test]
fn spm_encode_greedy_longest_match() {
    // "▁he", "▁", "h", "e" — greedy picks the longest match "▁he".
    let toks = ["<unk>", "\u{2581}he", "\u{2581}", "h", "e"];
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "spm");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    let g = tok_gguf(&kvs, 2);
    let tk = GgufTokenizer::from_gguf(&g).unwrap();
    // "he" → dummy space → "▁he" (id 1); empty string encodes to empty.
    assert_eq!(tk.encode("he"), vec![1]);
    assert!(tk.encode("").is_empty());
}

#[test]
fn spm_encode_is_bounded_and_roundtrips_on_long_input() {
    // A long input must encode quickly (the longest-match window is capped at
    // the longest vocab token) and decode back exactly. Before the cap this
    // was O(n³) and effectively hung on any real corpus.
    let toks = ["<unk>", "\u{2581}", "a", "b", "ab"];
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "spm");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    let g = tok_gguf(&kvs, 2);
    let tk = GgufTokenizer::from_gguf(&g).unwrap();
    assert_eq!(tk.max_token_len, 5); // "<unk>"
    let input = "ab".repeat(10_000); // 20k chars — O(n³) would never finish
    let ids = tk.encode(&input);
    assert!(!ids.is_empty());
    assert_eq!(tk.decode(&ids), input, "SPM long-input round-trip");
}

#[test]
fn bpe_roundtrips_long_input_with_reused_key_buffer() {
    // Exercises the reused merge-key buffer across many pairs; byte-level BPE
    // round-trips exactly for in-vocab bytes.
    let toks = ["a", "b", "c", "\u{0120}", "ab", "abc", "\u{0120}a"];
    let merges = ["a b", "ab c", "\u{0120} a"];
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    kv_str_array(&mut kvs, "tokenizer.ggml.merges", &merges);
    let g = tok_gguf(&kvs, 3);
    let tk = GgufTokenizer::from_gguf(&g).unwrap();
    let input = "abc abc abc abc abc";
    assert_eq!(tk.decode(&tk.encode(input)), input, "BPE round-trip");
}
