use super::*;

#[test]
fn the_old_request_shape_still_parses_with_cli_defaults() {
    let p = params("m");
    assert_eq!((p.lossy, p.ctx, p.force), (false, 0, false));
    assert_eq!(p.quant, "f32");
    assert!(p.test_path.is_none() && p.resume.is_none());
}

#[test]
fn a_ferrum_model_row_equals_the_library_and_the_cli_json() {
    let dir = scratch("slm");
    let model = tiny_model(&dir);
    let text = "the lazy dog. the quick brown fox.";
    let rows = evaluate_now(&params(&model)).unwrap();
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    let ev = GenerativeSLM::load(&model).unwrap().evaluate(text).unwrap();
    assert_eq!(r.label, "held-out");
    assert_eq!(r.model, "m.gguf");
    assert_eq!(r.num_predictions, ev.num_predictions);
    assert_eq!(r.cross_entropy.to_bits(), ev.cross_entropy.to_bits());
    assert_eq!(r.perplexity.to_bits(), ev.perplexity.to_bits());
    assert_eq!(r.bytes, text.len());
    // bits/byte is `eval`'s formula, and the JSON has exactly `eval --json`'s keys.
    let bpb = f64::from(ev.cross_entropy) * ev.num_predictions as f64
        / std::f64::consts::LN_2
        / text.len() as f64;
    assert_eq!(r.bits_per_byte, bpb);
    let keys: Vec<&str> = r
        .report
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let mut want = [
        "perplexity",
        "cross_entropy_nats",
        "bits_per_token",
        "bits_per_byte",
        "tokens",
        "bytes",
        "seconds",
    ];
    want.sort_unstable();
    let mut got = keys.clone();
    got.sort_unstable();
    assert_eq!(got, want);
    assert_eq!(r.report["tokens"], ev.num_predictions);
    assert_eq!(r.report["bytes"], text.len());
    assert_eq!(r.report["bits_per_byte"], bpb);
    assert!(r.seconds >= 0.0 && r.report["seconds"].as_f64().unwrap() == r.seconds);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_test_file_adds_a_second_row_and_lossy_decoding_is_opt_in() {
    let dir = scratch("pair");
    let model = tiny_model(&dir);
    let held = dir.join("held.txt");
    let test = dir.join("test.txt");
    std::fs::write(&held, "the quick brown fox jumps over the lazy dog. ").unwrap();
    std::fs::write(&test, b"the lazy dog \xff jumps over the fox. ").unwrap(); // invalid UTF-8
    let mut p = params(&model);
    p.text = None;
    p.text_path = Some(held.to_string_lossy().into_owned());
    p.test_path = Some(test.to_string_lossy().into_owned());
    let e = evaluate_now(&p).unwrap_err();
    assert!(e.contains("not valid") || e.contains("UTF-8"), "{e}");
    assert!(e.contains("lossily"), "{e}");
    p.lossy = true;
    let rows = evaluate_now(&p).unwrap();
    assert_eq!(
        rows.iter().map(|r| r.label.as_str()).collect::<Vec<_>>(),
        ["held-out", "test"]
    );
    let slm = GenerativeSLM::load(&model).unwrap();
    let lossy = String::from_utf8_lossy(b"the lazy dog \xff jumps over the fox. ").into_owned();
    assert_eq!(
        rows[1].num_predictions,
        slm.evaluate(&lossy).unwrap().num_predictions
    );
    assert_eq!(rows[1].bytes, lossy.len());
    // Pasted text wins over the held-out file; the test file is still scored.
    p.text = Some("the lazy dog.".into());
    let rows = evaluate_now(&p).unwrap();
    assert_eq!(rows[0].bytes, "the lazy dog.".len());
    assert_eq!(rows.len(), 2);
    let _ = std::fs::remove_dir_all(dir);
}
