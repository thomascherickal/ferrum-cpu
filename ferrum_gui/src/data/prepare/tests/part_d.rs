use super::*;

#[test]
fn progress_streams_and_a_cancel_mid_run_leaves_the_previous_outputs_untouched() {
    let d = tmp("cancel");
    let big = d.join("big.txt");
    let docs: Vec<String> = (0..5000)
        .map(|i| format!("a document of text number {i}"))
        .collect();
    std::fs::write(&big, docs.join(DOC_SEP)).unwrap();
    let out = d.join("out");
    let p = params(&[&big], &out);

    let mut seen = Vec::new();
    do_prepare(&p, StopCondition::none(), &mut |x| seen.push(x)).unwrap();
    assert!(
        seen.len() >= 4,
        "start, every 2048 documents, end: {seen:?}"
    );
    assert!(seen.windows(2).all(|w| w[0].bytes_done <= w[1].bytes_done));
    let last = seen.last().unwrap();
    assert_eq!((last.bytes_done, last.documents), (last.bytes_total, 5000));
    let before = read(&out, "train.txt");

    // Cancel as soon as the first mid-file report arrives.
    let stop = StopCondition::none();
    let flag = stop.cancel_flag();
    let e = do_prepare(&p, stop, &mut |x| {
        if x.documents >= 2048 {
            flag.store(true, Ordering::Relaxed);
        }
    })
    .unwrap_err();
    assert_eq!(e, slm_cli::prepare::CANCELLED);
    assert_eq!(
        read(&out, "train.txt"),
        before,
        "the previous output is untouched"
    );
    assert!(!out.join("train.txt.part").exists() && !out.join("manifest.json.part").exists());
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn the_folder_walk_skips_hidden_files_and_the_output_folder() {
    let d = tmp("walk");
    let (_, sub) = corpus(&d);
    let out = d.join("more").join("out"); // inside the input folder
    let r = do_prepare(&params(&[&sub], &out), StopCondition::none(), &mut |_| {}).unwrap();
    assert_eq!(r.files, 1, "only b.txt: .hidden is skipped");
    // A second run does not feed the first run's outputs back in.
    let again = do_prepare(&params(&[&sub], &out), StopCondition::none(), &mut |_| {}).unwrap();
    assert_eq!(again.files, 1);
    assert_eq!(again.train.documents, r.train.documents);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn a_form_with_only_inputs_and_an_output_folder_gets_the_cli_defaults() {
    let p: PrepareParams =
        serde_json::from_str(r#"{"inputs": ["a.txt"], "outDir": "out"}"#).unwrap();
    assert_eq!(
        (p.val_frac, p.test_frac, p.seed, p.min_chars),
        (0.05, 0.05, 42, 1)
    );
    assert_eq!((p.max_chars, p.doc_sep.as_str()), (0, DOC_SEP));
    assert!(!(p.dedup || p.nfkc || p.lowercase || p.strip_gutenberg || p.lossy));
}
