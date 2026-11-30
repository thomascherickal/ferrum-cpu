use super::*;

#[test]
fn the_gui_writes_what_the_cli_library_writes_for_the_same_options() {
    let d = tmp("same");
    let (a, sub) = corpus(&d);
    let out = d.join("out");
    let p = params(&[&a, &sub], &out);

    // The reference: the library the CLI calls, with options written out by hand.
    let args: Vec<String> = [
        "--input",
        &a.to_string_lossy(),
        "--input",
        &sub.to_string_lossy(),
        "--out",
        &out.to_string_lossy(),
        "--nfkc",
        "--min-chars",
        "10",
        "--max-chars",
        "0",
        "--dedup",
        "--val-frac",
        "0.1",
        "--test-frac",
        "0.1",
        "--seed",
        "7",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let o = PrepareOptions {
        inputs: vec![a.to_string_lossy().into(), sub.to_string_lossy().into()],
        out: out.to_string_lossy().into(),
        doc_sep: DOC_SEP.into(),
        lossy: false,
        nfkc: true,
        lowercase: false,
        strip_gutenberg: false,
        min_chars: 10,
        max_chars: 0,
        dedup: true,
        val_frac: 0.1,
        test_frac: 0.1,
        seed: 7,
        args,
        stop: StopCondition::none(),
    };
    let want = prepare(&o, &mut |_| {}).unwrap();
    let files = ["train.txt", "val.txt", "test.txt", "manifest.json"];
    let want_bytes: Vec<Vec<u8>> = files.iter().map(|f| read(&out, f)).collect();
    assert_eq!(
        want.documents.iter().sum::<u64>(),
        300,
        "302 documents; a duplicate and a too-short one dropped"
    );
    assert_eq!(want.rejected["duplicate"], 1);
    assert_eq!(want.rejected["too_short"], 1);

    // The GUI path, into the same folder: every file byte for byte, including the manifest.
    std::fs::remove_dir_all(&out).unwrap();
    let got = do_prepare(&p, StopCondition::none(), &mut |_| {}).unwrap();
    for (f, w) in files.iter().zip(&want_bytes) {
        assert_eq!(
            &read(&out, f),
            w,
            "{f} differs from the CLI library's output"
        );
    }
    assert_eq!(got.summary, want.summary(&o));
    assert_eq!(got.files, 2);
    assert_eq!(
        [got.train.documents, got.val.documents, got.test.documents],
        want.documents
    );
    assert_eq!(got.train.path, out.join("train.txt").to_string_lossy());
    assert_eq!(got.train.bytes, read(&out, "train.txt").len() as u64);
    assert_eq!(got.rejected, want.rejected);
    assert_eq!(
        got.manifest_path,
        out.join("manifest.json").to_string_lossy()
    );
    assert_eq!(got.lossy_repaired, 0);
    // NFKC folded the "fi" ligature in the splits.
    assert!(!String::from_utf8(read(&out, "train.txt"))
        .unwrap()
        .contains('\u{FB01}'));
    let _ = std::fs::remove_dir_all(d);
}
