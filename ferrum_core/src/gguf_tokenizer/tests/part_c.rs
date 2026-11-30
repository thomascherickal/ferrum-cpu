use super::*;

#[test]
fn encode_segments_atomic_special_vs_multi_id_fallback() {
    // `<|im_start|>` is a real vocab entry (an atomic special token); "h"/"i"
    // are ordinary single-char BPE pieces with no merges between them.
    let toks = ["<|im_start|>", "h", "i"];
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
    kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
    let g = tok_gguf(&kvs, 2);
    let tk = GgufTokenizer::from_gguf(&g).unwrap();

    // In-vocab special → exactly one id (not shredded by BPE).
    assert_eq!(
        encode_segments(&tk, &[Segment::Special("<|im_start|>")]),
        vec![0]
    );
    // A "special" string absent from the vocab falls back to plain-text
    // encoding — degraded (2 ids for "hi") but still functional.
    assert_eq!(encode_segments(&tk, &[Segment::Special("hi")]), vec![1, 2]);
    assert_eq!(
        encode_segments(&tk, &[Segment::Text("hi".into())]),
        vec![1, 2]
    );
}

#[test]
fn unsupported_or_missing_tokenizer_errors() {
    let mut kvs = Vec::new();
    kv_str(&mut kvs, "tokenizer.ggml.model", "wordpiece");
    let g = tok_gguf(&kvs, 1);
    assert!(GgufTokenizer::from_gguf(&g).is_err());

    // No tokenizer metadata at all.
    let empty = tok_gguf(&[], 0);
    assert!(GgufTokenizer::from_gguf(&empty).is_err());
}

#[test]
fn gpt2_byte_tables_are_a_bijection() {
    let (enc, dec) = gpt2_byte_tables();
    for b in 0u16..256 {
        let b = b as u8;
        assert_eq!(
            dec.get(&enc[b as usize]),
            Some(&b),
            "byte {b} not invertible"
        );
    }
    assert_eq!(dec.len(), 256, "encoder is not injective");
    // Space maps to the BPE marker 'Ġ' (U+0120).
    assert_eq!(enc[b' ' as usize], '\u{0120}');
}

#[test]
fn pretokenize_attaches_leading_space() {
    assert_eq!(
        pretokenize("hi there"),
        vec!["hi".to_string(), " there".to_string()]
    );
    assert_eq!(
        pretokenize("a1!"),
        vec!["a".to_string(), "1".to_string(), "!".to_string()]
    );
}

#[test]
fn every_llama_cpp_pre_tokenizer_that_defaults_to_bos_is_recognised() {
    let toks = ["<s>", "a", "b", "\u{2581}"];
    let build = |pre: &str| {
        let mut kvs = Vec::new();
        kv_str(&mut kvs, "tokenizer.ggml.model", "gpt2");
        kv_str(&mut kvs, "tokenizer.ggml.pre", pre);
        kv_str_array(&mut kvs, "tokenizer.ggml.tokens", &toks);
        kv_u32(&mut kvs, "tokenizer.ggml.bos_token_id", 0);
        GgufTokenizer::from_gguf(&tok_gguf(&kvs, 4)).unwrap()
    };
    for pre in [
        "llama3",
        "llama-v3",
        "llama-bpe",
        "falcon3",
        "falcon-h1",
        "pixtral",
        "midm-2.0",
        "lfm2",
        "jina-v5-nano",
        "tekken",
        "chameleon",
    ] {
        assert_eq!(build(pre).prefix_bos(), Some(0), "{pre}");
    }
    assert_eq!(build("gpt2").prefix_bos(), None);
}
