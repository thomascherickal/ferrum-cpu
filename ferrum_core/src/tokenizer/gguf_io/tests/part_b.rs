use super::*;

/// Pins the documented leniency: the type of a text token is not inspected
/// (foreign GPT-2 GGUFs label them inconsistently), only specials must be control.
#[test]
fn from_gguf_vocab_ignores_token_types_of_text_tokens() {
    let t = small_tok();
    let (tk, mg, mut ty) = gguf_parts(&t);
    let n_text = 256 + mg.len();
    for (i, ty) in ty.iter_mut().enumerate().take(n_text) {
        *ty = [1, 4, 5, 6][i % 4]; // normal / user-defined / unused / byte
    }
    let back = ByteBpeTokenizer::from_gguf_vocab(&tk, &mg, &ty).unwrap();
    assert_eq!(back.encode_state(), t.encode_state());
}

#[test]
fn from_gguf_vocab_rejects_duplicate_special_names() {
    let mut t = small_tok();
    t.add_special_token("<pad>").unwrap();
    let (mut tk, mg, mut ty) = gguf_parts(&t);
    tk.push("<pad>".into()); // same name twice: ids after it would silently shift
    ty.push(3);
    assert!(ByteBpeTokenizer::from_gguf_vocab(&tk, &mg, &ty).is_err());
}

#[test]
fn from_gguf_vocab_multibyte_first_char_split_follows_llama_cpp() {
    // Merge lines split at the first space after index 1, so a left token whose
    // first char is multi-byte (e.g. 'Ġ') still parses.
    let t = ByteBpeTokenizer::train(&"the the the the ".repeat(10), 300).unwrap();
    let (tk, mg, ty) = gguf_parts(&t);
    assert!(mg.iter().any(|m| m.starts_with('Ġ')), "{mg:?}");
    let back = ByteBpeTokenizer::from_gguf_vocab(&tk, &mg, &ty).unwrap();
    assert_eq!(back.encode(" the the"), t.encode(" the the"));
}

#[test]
fn tokenizer_file_is_gguf_and_roundtrips() {
    let tok = trained_tok();
    let b = tok.to_gguf_bytes();
    assert_eq!(&b[..4], b"GGUF");
    let back = ByteBpeTokenizer::from_gguf_bytes(&b).unwrap();
    assert_eq!(back.encode_state(), tok.encode_state());
    assert_eq!(back.gguf_tokens(), tok.gguf_tokens());
    assert!(ByteBpeTokenizer::from_gguf_bytes(b"256;257").is_err());
    let g = crate::gguf::Gguf::parse(b).unwrap();
    assert_eq!(g.architecture(), Some("ferrum-tokenizer"));
    assert_eq!(
        g.meta("tokenizer.ggml.model").and_then(|v| v.as_str()),
        Some("gpt2")
    );
    for k in ["tokens", "merges", "token_type"] {
        assert!(g.meta(&format!("tokenizer.ggml.{k}")).is_some(), "{k}");
    }
    assert_eq!(
        g.meta("tokenizer.ferrum.state").and_then(|v| v.as_str()),
        Some(tok.encode_state().as_str())
    );
}

#[test]
fn tokenizer_file_roundtrips_byte_level_and_no_specials() {
    for tok in [
        ByteBpeTokenizer::byte_level(),
        ByteBpeTokenizer::train("low lower lowest low low", 300).unwrap(),
    ] {
        let back = ByteBpeTokenizer::from_gguf_bytes(&tok.to_gguf_bytes()).unwrap();
        assert_eq!(back.encode_state(), tok.encode_state());
        assert_eq!(back.encode("low lowest"), tok.encode("low lowest"));
    }
}

#[test]
fn tokenizer_file_old_text_form_is_a_clear_error() {
    let old = trained_tok().encode_state();
    for bytes in [old.as_bytes(), b"256;257"] {
        let e = ByteBpeTokenizer::from_gguf_bytes(bytes)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("old tokenizer file (pre-GGUF)"), "{e}");
        assert!(e.contains("delete it to retrain the tokenizer"), "{e}");
    }
}

#[test]
fn tokenizer_file_empty_or_tiny_is_truncated_not_old() {
    for bytes in [&b""[..], b"G", b"256"] {
        let e = ByteBpeTokenizer::from_gguf_bytes(bytes)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("empty or truncated tokenizer file"), "{e}");
        assert!(!e.contains("pre-GGUF"), "{e}");
    }
}
