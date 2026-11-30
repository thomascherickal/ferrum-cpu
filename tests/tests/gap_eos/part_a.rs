use super::*;

#[test]
fn separator_trains_as_eos_token_and_generation_stops_there() {
    let slm = train();
    let tok = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state).unwrap();
    let eos = tok.eos_id().expect("EOS reserved");
    let ids = tok.encode_docs(&corpus());
    assert_eq!(
        ids.iter().filter(|&&i| i == eos).count(),
        19,
        "one EOS per separator"
    );
    // the literal separator never survives as byte pieces
    assert!(!tok.decode(&ids).contains("endoftext"));

    let p = SamplingParams::with_temperature(0.0);
    let g = slm
        .generate_tokens("The cat sat on mat", 200, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(format!("{:?}", g.stop_reason), "Eos", "text: {:?}", g.text);
    assert!(!g.text.contains("endoftext"), "{:?}", g.text);
    assert!(
        g.n_tokens < 40,
        "stopped at the end of the document, n={}",
        g.n_tokens
    );
}

#[test]
fn gguf_roundtrip_keeps_eos_and_generation_identical() {
    let slm = train();
    let p = SamplingParams::with_temperature(0.0);
    let want = slm
        .generate_tokens("The cat sat on mat", 200, &[], &p, &mut Rng::new(1))
        .unwrap();
    let bytes = to_gguf(&slm.model, &slm.norm, &slm.meta, QPrec::F32).unwrap();
    let (m, n, me) = from_gguf(&bytes).unwrap();
    let back = GenerativeSLM::new(m, n, me);
    let got = back
        .generate_tokens("The cat sat on mat", 200, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(got.text, want.text);
    assert_eq!(format!("{:?}", got.stop_reason), "Eos");
}
