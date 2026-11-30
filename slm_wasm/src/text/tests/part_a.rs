use super::*;

#[test]
fn info_describes_the_model() {
    for (name, lib, w) in models() {
        let info = w.info();
        let want = format!(
            "\"params\":{},\"vocab\":{},\"context\":16,",
            lib.model.num_params(),
            lib.meta.output_dim
        );
        assert!(info.contains(&want), "{name}: {info}");
        let tok = if name.starts_with("bpe") {
            "bpe"
        } else {
            "char"
        };
        assert!(
            info.ends_with(&format!("\"tokenizer\":\"{tok}\"}}")),
            "{info}"
        );
        let quant = if name == "bpe-int8" { "int8" } else { "f32" };
        assert!(info.contains(&format!("\"quant\":\"{quant}\"")), "{info}");
    }
}

#[test]
fn encode_and_decode_match_the_library_and_round_trip() {
    for (name, lib, w) in models() {
        for text in ["the cat sat on the mat.", "dog", ""] {
            let ids = w.encode(text).unwrap();
            let want: Vec<u32> = lib
                .encode_text(text)
                .unwrap()
                .into_iter()
                .map(|i| i as u32)
                .collect();
            assert_eq!(ids, want, "{name}: {text:?}");
            assert_eq!(w.decode(&ids).unwrap(), text, "{name}: {text:?}");
        }
        // Ids beyond the vocabulary are skipped, not an error.
        assert_eq!(w.decode(&[u32::MAX]).unwrap(), "", "{name}");
    }
    // A character the character-level vocabulary does not have is an error.
    let (_, _, ch) = models().pop().unwrap();
    assert!(ch.encode("Z☃").is_err());
}

#[test]
fn generate_equals_the_library_for_the_same_seed() {
    let cases = [
        params(30, 0.0, 0, 1.0, 1.0, 1, &[]),
        params(30, 0.8, 0, 1.0, 1.0, 7, &[]),
        params(30, 1.0, 5, 0.9, 1.2, 42, &[]),
        params(40, 0.7, 0, 1.0, 1.0, 5, &["sat", "."]),
        params(0, 0.8, 0, 1.0, 1.0, 5, &[]),
    ];
    for (name, lib, w) in models() {
        for (i, p) in cases.iter().enumerate() {
            let want = lib
                .generate_tokens(
                    "the cat",
                    p.max_tokens,
                    &p.stop,
                    &p.sampling,
                    &mut Rng::new(p.seed),
                )
                .unwrap()
                .text;
            assert_eq!(w.generate("the cat", p).unwrap(), want, "{name} case {i}");
        }
        // Different seeds at temperature > 0 give different text (the seed is used).
        let a = w
            .generate("the", &params(40, 1.5, 0, 1.0, 1.0, 1, &[]))
            .unwrap();
        let b = w
            .generate("the", &params(40, 1.5, 0, 1.0, 1.0, 2, &[]))
            .unwrap();
        assert_ne!(a, b, "{name}");
    }
}
