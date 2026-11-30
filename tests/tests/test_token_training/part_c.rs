use super::*;

#[test]
fn a_mismatched_tokenizer_a_short_file_and_a_bad_split_are_refused() {
    let f = Fixture::new("errs");
    let cfg = f.cfg(1);
    let val = |v: f32| ValidationConfig {
        val_fraction: v,
        patience: 0,
    };
    let train = |tok: &ByteBpeTokenizer, name: &str| {
        let mut file = f.open(name);
        GenerativeSLM::train_transformer_tokens(
            &mut file,
            tok,
            &cfg,
            1,
            &mut Rng::new(1),
            |_, _| {},
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
    };
    let other = ByteBpeTokenizer::train_with_docs(&corpus(), 280).unwrap();
    assert!(train(&other, "t.tok.gguf")
        .unwrap_err()
        .contains("not the tokenizer"));
    f.write_tokens("short.tok.gguf", &f.ids[..16]);
    assert!(train(&f.tok, "short.tok.gguf")
        .unwrap_err()
        .contains("more tokens than the context"));
    for (v, want) in [
        (0.0, "open interval"),
        (1.0, "open interval"),
        (0.99, "lower --val"),
    ] {
        let mut file = f.open("t.tok.gguf");
        let e = GenerativeSLM::train_transformer_tokens_validated(
            &mut file,
            &f.tok,
            &cfg,
            1,
            &val(v),
            &mut Rng::new(1),
            |_| {},
        )
        .err()
        .expect("must fail")
        .to_string();
        assert!(e.contains(want), "{v}: {e}");
    }
}
