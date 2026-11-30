use super::*;

/// Round 3: a tokenizer array whose declared count dwarfs the file is
/// rejected while parsing, before `from_gguf` sizes its maps by it.
#[test]
fn hostile_token_array_count_is_rejected_before_allocating() {
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "llama");
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"] {
        let mut k = kvs.clone();
        put_str(&mut k, key);
        put_u32(&mut k, 9); // VT_ARRAY
        put_u32(&mut k, 8); // of strings
        put_u64(&mut k, 1 << 40);
        let mut bytes = Vec::new();
        put_u32(&mut bytes, 0x4655_4747);
        put_u32(&mut bytes, 3);
        put_u64(&mut bytes, 0);
        put_u64(&mut bytes, 2);
        bytes.extend_from_slice(&k);
        let t = std::time::Instant::now();
        let e = Gguf::parse(bytes).err().expect("must be rejected");
        assert!(e.to_string().contains("array count exceeds"), "{e}");
        assert!(t.elapsed().as_secs() < 5);
    }
}

#[test]
fn from_gguf_with_an_empty_token_table_is_refused() {
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "llama");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &[]);
    let e = GgufTokenizer::from_gguf(&tok_gguf(&kvs, 2)).err().unwrap();
    assert!(e.to_string().contains("tokens is empty"), "{e}");
}

#[test]
fn pretokenize_groups_runs_of_non_space_whitespace() {
    assert_eq!(pretokenize("a\n\t b"), vec!["a", "\n\t ", "b"]);
}

#[test]
fn from_gguf_without_a_token_table_is_refused() {
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "llama");
    let e = GgufTokenizer::from_gguf(&tok_gguf(&kvs, 1)).err().unwrap();
    assert!(
        e.to_string().contains("missing tokenizer.ggml.tokens"),
        "{e}"
    );
}

#[test]
fn bpe_roundtrips_via_merges() {
    // Vocab of single-byte GPT-2 chars plus a few merges so "ab"+"c" forms.
    // bytes: 'a','b','c',' ' → GPT-2 chars 'a','b','c','Ġ'.
    let toks = ["a", "b", "c", "\u{0120}", "ab", "abc", "\u{0120}a"];
    let merges = ["a b", "ab c", "\u{0120} a"];
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    kv_str_array(&mut kvs, "tokenizer.ggml.merges", &merges);
    kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 0);
    let g = tok_gguf(&kvs, 4);

    let tk = GgufTokenizer::from_gguf(&g).unwrap();
    assert_eq!(tk.model(), TokModel::Bpe);
    // "abc" merges a+b→ab, ab+c→abc ⇒ single token id 5.
    assert_eq!(tk.encode("abc"), vec![5]);
    // decode is the exact inverse.
    assert_eq!(tk.decode(&[5]), "abc");
    // " a" → leading space attaches: 'Ġ'+'a' merges to "Ġa" (id 6).
    assert_eq!(tk.encode(" a"), vec![6]);
    assert_eq!(tk.decode(&tk.encode("abc")), "abc");
}
