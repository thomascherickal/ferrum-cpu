use super::*;

#[test]
fn evaluate_errors_name_the_problem() {
    let dir = scratch("err");
    let model = tiny_model(&dir);
    let mut p = params(&model);
    p.text = Some("  ".into());
    assert!(evaluate_now(&p)
        .unwrap_err()
        .contains("provide held-out text"));
    p.text_path = Some(dir.join("nope.txt").to_string_lossy().into_owned());
    assert!(evaluate_now(&p).unwrap_err().contains("does not exist"));
    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "  \n").unwrap();
    p.text_path = Some(empty.to_string_lossy().into_owned());
    assert!(evaluate_now(&p).unwrap_err().contains("is empty"));
    p.text_path = None;
    p.text = Some("ok".into());
    p.model_path = dir.join("missing.gguf").to_string_lossy().into_owned();
    assert!(evaluate_now(&p).unwrap_err().contains("does not exist"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_imported_gguf_is_scored_like_eval_gguf() {
    let dir = scratch("llama");
    let src = dir.join("base.gguf");
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();
    let text = "hi abc hi abc hi abc hi abc";
    let mut p = params(&src.to_string_lossy());
    p.text = Some(text.into());
    let rows = evaluate_now(&p).unwrap();
    assert_eq!(rows.len(), 1);

    // The library call `eval-gguf` makes: BOS prefix, window min(512, context).
    let g = Gguf::open(src.to_str().unwrap()).unwrap();
    let tok = GgufTokenizer::from_gguf(&g).unwrap();
    let model = g.load_llama_prec(None).unwrap();
    let mut ids: Vec<usize> = tok.prefix_bos().into_iter().collect();
    ids.extend(tok.encode(text));
    let score = model.score_rolling(&ids, 128).unwrap();
    let want = Stats::from_nll(-score.logprob, score.n_tokens);
    let r = &rows[0];
    assert_eq!(r.num_predictions, want.tokens);
    assert_eq!(r.cross_entropy.to_bits(), want.cross_entropy.to_bits());
    assert_eq!(r.perplexity.to_bits(), want.perplexity.to_bits());
    assert_eq!(r.uniform_baseline, 32.0);
    assert_eq!(r.report["tokens"], want.tokens);

    // Another precision and an explicit window run; a bad window or precision is refused.
    p.quant = "int8".into();
    p.ctx = 16;
    assert!(evaluate_now(&p).is_ok());
    p.ctx = 1;
    assert!(evaluate_now(&p).unwrap_err().contains("window"));
    p.ctx = 129;
    assert!(evaluate_now(&p).unwrap_err().contains("between 2 and 128"));
    p.ctx = 0;
    p.quant = "int3".into();
    assert!(evaluate_now(&p).unwrap_err().contains("quant"));
    p.quant = "f32".into();
    p.resume = Some(dir.join("none.flck").to_string_lossy().into_owned());
    assert!(evaluate_now(&p).unwrap_err().contains("does not exist"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_text_of_one_token_cannot_be_scored() {
    let dir = scratch("short");
    let src = dir.join("base.gguf");
    let tiny = crate::test_support::Tiny {
        add_bos: Some(false),
        ..Default::default()
    };
    std::fs::write(&src, tiny.build()).unwrap();
    let mut p = params(&src.to_string_lossy());
    p.text = Some("h".into());
    assert_eq!(
        evaluate_now(&p).unwrap_err(),
        "the held-out text is too short: scoring needs at least two tokens"
    );
    let _ = std::fs::remove_dir_all(dir);
}
