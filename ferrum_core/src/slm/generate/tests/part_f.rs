use super::*;

#[test]
fn generate_tokens_rejects_non_transformer_and_legacy_models() {
    let slm = bias_only_slm();
    let err = slm
        .generate_tokens("ab", 3, &[], &greedy(), &mut Rng::new(1))
        .unwrap_err()
        .to_string();
    assert!(err.contains("needs a transformer model"), "{err}");
    let mut legacy = tiny_char_slm();
    legacy.meta.task = TaskType::Classification;
    assert!(legacy
        .generate_tokens("ab", 3, &[], &greedy(), &mut Rng::new(1))
        .is_err());
    let mut bad = tiny_bpe_slm();
    bad.meta.tokenizer_state = "1,2,3".into();
    assert!(bad
        .generate_tokens("ab", 3, &[], &greedy(), &mut Rng::new(1))
        .is_err());
}

#[test]
fn drain_utf8_handles_valid_invalid_and_incomplete() {
    let drain = |bytes: &[u8]| {
        let mut pending = bytes.to_vec();
        let mut out = String::new();
        drain_utf8(&mut pending, &mut out);
        (out, pending)
    };
    assert_eq!(drain(b""), (String::new(), vec![]));
    assert_eq!(drain(b"abc"), ("abc".into(), vec![]));
    assert_eq!(
        drain("h\u{e9}llo".as_bytes()),
        ("h\u{e9}llo".into(), vec![])
    );
    // Incomplete trailing sequence waits for the next token.
    assert_eq!(drain(&[0xC3]), (String::new(), vec![0xC3]));
    assert_eq!(drain(b"a\xE2\x82"), ("a".into(), vec![0xE2, 0x82]));
    // Invalid bytes become U+FFFD like from_utf8_lossy.
    assert_eq!(drain(&[0xFF, b'a']), ("\u{fffd}a".into(), vec![]));
    assert_eq!(
        drain(&[b'a', 0xFF, 0xFF, b'b']),
        ("a\u{fffd}\u{fffd}b".into(), vec![])
    );
    // Invalid followed by an incomplete tail: replace, keep the tail.
    assert_eq!(drain(&[0xFF, 0xC3]), ("\u{fffd}".into(), vec![0xC3]));
    // A lead byte followed by a non-continuation is invalid, the next char is kept.
    assert_eq!(drain(&[0xC3, b'a']), ("\u{fffd}a".into(), vec![]));
    // Appending: existing output is preserved.
    let mut pending = "\u{e9}".as_bytes()[1..].to_vec();
    let mut out = String::from("x");
    drain_utf8(&mut pending, &mut out);
    assert_eq!(out, "x\u{fffd}");
    // Equivalent to lossy decoding for complete input.
    let bytes = [b'a', 0xF0, 0x9F, 0x98, 0x80, 0xC0, b'z'];
    assert_eq!(drain(&bytes).0, String::from_utf8_lossy(&bytes));
}

#[test]
fn generation_stops_at_eos_and_streams_the_same_text() {
    let slm = tiny_eos_slm();
    let p = greedy();
    let mut streamed = String::new();
    let out = slm
        .generate_stream_with("the cat", 200, &p, &mut Rng::new(1), |f| {
            streamed.push_str(f)
        })
        .unwrap();
    let g = slm
        .generate_tokens("the cat", 200, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Eos, "{g:?}");
    // The continuation ends at the document end (EOS), not at the budget.
    assert_eq!(out, format!("the cat{}", g.text));
    assert!(out.chars().count() < "the cat".len() + 200);
    assert_eq!(streamed, g.text);
    // With a stop string that never matches, EOS still ends generation.
    let until = slm
        .generate_until("the cat", 200, "#none#", &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(until, out);
}
