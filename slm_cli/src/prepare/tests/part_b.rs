use super::*;

#[test]
fn empty_train_split_and_bad_fractions_are_clean_errors_and_write_nothing() {
    let d = tmpdir("errors");
    std::fs::write(d.join("in.txt"), "   ").unwrap();
    let o = opts(
        vec![d.join("in.txt").to_string_lossy().into()],
        &d.join("out"),
    );
    let o_ok = PrepareOptions {
        val_frac: 0.5,
        test_frac: 0.5,
        ..opts(vec![], &d.join("out"))
    };
    assert!(run(&o_ok).unwrap_err().contains("sum to less than 1"));
    // The only document is empty, so nothing is left for train.
    let e = run(&o).unwrap_err();
    assert!(
        e.starts_with("train split is empty: 0 documents found"),
        "{e}"
    );
    let names: Vec<_> = std::fs::read_dir(d.join("out"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(
        names.is_empty(),
        "a failed run leaves nothing behind: {names:?}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn progress_is_reported_per_file_and_a_stop_ends_the_run_with_nothing_written() {
    let d = tmpdir("progress");
    for n in 0..3 {
        std::fs::write(d.join(format!("f{n}.txt")), format!("document number {n}")).unwrap();
    }
    let inputs = vec![d.to_string_lossy().into()];
    let out = d.join("out");
    let mut seen = Vec::new();
    run_with(&opts(inputs.clone(), &out), &mut seen);
    // One report at the start of each file, plus the closing one.
    assert_eq!(seen.len(), 4);
    assert_eq!((seen[0].file, seen[0].files, seen[0].bytes_done), (1, 3, 0));
    let last = seen.last().unwrap();
    assert_eq!((last.bytes_done, last.documents), (last.bytes_total, 3));
    assert!(last.bytes_total > 0);

    // A stop requested before the first document: error, no files, previous outputs kept.
    std::fs::write(out.join("train.txt"), "previous").unwrap();
    let o = opts(inputs, &out);
    o.stop
        .cancel_flag()
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(run(&o).unwrap_err(), CANCELLED);
    assert_eq!(
        std::fs::read_to_string(out.join("train.txt")).unwrap(),
        "previous"
    );
    assert!(!out.join("train.txt.part").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_progress_report_comes_every_progress_every_documents() {
    let d = tmpdir("every");
    let n = PROGRESS_EVERY as usize + 1;
    let text = (0..n)
        .map(|i| format!("doc {i}"))
        .collect::<Vec<_>>()
        .join("<|endoftext|>");
    std::fs::write(d.join("c.txt"), text).unwrap();
    let mut seen = Vec::new();
    run_with(
        &opts(
            vec![d.join("c.txt").to_string_lossy().into()],
            &d.join("out"),
        ),
        &mut seen,
    );
    // The start of the file, the report at document PROGRESS_EVERY, and the closing one.
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[1].documents, PROGRESS_EVERY);
    assert_eq!(seen[2].documents, n as u64);
    let _ = std::fs::remove_dir_all(&d);
}
