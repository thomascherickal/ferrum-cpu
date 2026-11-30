use super::*;

#[test]
fn training_reserves_eos_and_gguf_vocab_roundtrips() {
    // Needs enough distinct words that 43 merges exist (re-derived: the
    // brief's 4-word corpus runs out of repeated pairs at 272 tokens).
    let corpus: String = (0..200)
        .map(|i| format!("the cat{i} sat{} on mat{}. ", i % 13, i % 7))
        .collect::<String>()
        .repeat(2);
    let tok = ByteBpeTokenizer::train(&corpus, 300).unwrap();
    assert_eq!(tok.vocab_size(), 300);
    assert_eq!(tok.eos_id(), Some(299));
    let (t, m, ty) = (tok.gguf_tokens(), tok.gguf_merges(), tok.gguf_token_types());
    assert_eq!(t.len(), 300);
    assert_eq!(t[b' ' as usize], "Ġ");
    assert_eq!(t[299], "<|endoftext|>");
    assert_eq!(ty[299], 3);
    assert!(m.iter().all(|x| x.matches(' ').count() == 1));
    let back = ByteBpeTokenizer::from_gguf_vocab(&t, &m, &ty).unwrap();
    assert_eq!(back.encode_state(), tok.encode_state());
    let text = "the cat sat. ünïcode 123";
    assert_eq!(back.encode(text), tok.encode(text));
}

#[test]
fn from_gguf_vocab_rejects_bad_merges() {
    let tok = ByteBpeTokenizer::train(&"abab cdcd ".repeat(10), 280).unwrap();
    let (t, mut m, ty) = (tok.gguf_tokens(), tok.gguf_merges(), tok.gguf_token_types());
    m[0] = "zz\u{1F338} yy".into();
    assert!(ByteBpeTokenizer::from_gguf_vocab(&t, &m, &ty).is_err());
}

#[test]
fn gguf_tokens_map_every_byte_through_the_table() {
    let t = small_tok();
    let toks = t.gguf_tokens();
    for b in 0..=255u8 {
        assert_eq!(toks[b as usize], byte_to_unicode(b).to_string(), "byte {b}");
    }
    // a merged token is the concatenation of its parts' mapped chars
    let m = t.gguf_merges();
    for (i, line) in m.iter().enumerate() {
        let (l, r) = line.split_once(' ').unwrap();
        assert_eq!(format!("{l}{r}"), toks[256 + i]);
    }
    // multi-byte UTF-8 (ü = C3 BC) is two mapped chars (Ã¼), not one raw ü
    assert_eq!((toks[0xC3].as_str(), toks[0xBC].as_str()), ("Ã", "¼"));
}

#[test]
fn from_gguf_vocab_error_paths() {
    let t = small_tok();
    let (tk, mg, ty) = gguf_parts(&t);
    assert!(mg.len() >= 3);
    let err = |tk: &[String], mg: &[String], ty: &[i32]| {
        ByteBpeTokenizer::from_gguf_vocab(tk, mg, ty)
            .err()
            .map(|e| e.to_string())
    };
    // lengths
    assert!(err(&tk[..tk.len() - 3], &mg, &ty[..ty.len() - 3])
        .unwrap()
        .contains("tokens"));
    assert!(err(&tk, &mg, &ty[1..]).unwrap().contains("types"));
    // byte table
    let mut bad = tk.clone();
    bad.swap(65, 66);
    assert!(err(&bad, &mg, &ty).unwrap().contains("is not byte"));
    // merge line without a separator / with unknown parts / forward reference
    let mut m = mg.clone();
    m[1] = "nospace".into();
    assert!(err(&tk, &m, &ty).unwrap().contains("bad merge"));
    let mut m = mg.clone();
    m[1] = "ZZ YY".into();
    assert!(err(&tk, &m, &ty).unwrap().contains("not a token"));
    let mut m = mg.clone();
    let j = t
        .merges
        .iter()
        .position(|&(a, b)| a >= 256 || b >= 256)
        .unwrap();
    m[0] = mg[j].clone(); // refers to a merged token that does not exist yet
    assert!(err(&tk, &m, &ty).unwrap().contains("later token"));
    // token that is not the concatenation of its merge
    let mut bad = tk.clone();
    bad.swap(256, 257);
    assert!(err(&bad, &mg, &ty).unwrap().contains("is not merge"));
    // non-control token after the merges
    let mut ty2 = ty.clone();
    *ty2.last_mut().unwrap() = 1;
    assert!(err(&tk, &mg, &ty2).unwrap().contains("not control"));
    // invalid special name (contains ',')
    let mut bad = tk.clone();
    *bad.last_mut().unwrap() = "a,b".into();
    assert!(err(&bad, &mg, &ty).is_some());
    // empty merge list / no specials is fine
    let byte_only = ByteBpeTokenizer::from_gguf_vocab(&tk[..256], &[], &ty[..256]).unwrap();
    assert_eq!((byte_only.vocab_size(), byte_only.num_special()), (256, 0));
}
