use super::*;

#[test]
fn errors_name_the_problem_in_the_guis_words() {
    let d = tmp("errors");
    let out = d.join("out");
    let f = d.join("one.txt");
    std::fs::write(&f, "   \n  ").unwrap();

    // Nothing usable in the input: the empty-train-split message.
    let e = do_prepare(&params(&[&f], &out), StopCondition::none(), &mut |_| {}).unwrap_err();
    assert!(e.starts_with("train split is empty"), "{e}");
    assert!(
        e.contains("change the document separator") && !e.contains("--doc-sep"),
        "{e}"
    );
    assert!(
        !out.join("train.txt").exists(),
        "a failed run writes nothing"
    );

    // Invalid UTF-8 names the file and the byte, and points at the checkbox, not at a flag.
    let bad = d.join("bad.txt");
    std::fs::write(&bad, b"fine text here\xff and more").unwrap();
    let e = do_prepare(&params(&[&bad], &out), StopCondition::none(), &mut |_| {}).unwrap_err();
    assert!(
        e.contains(&*bad.to_string_lossy()) && e.contains("invalid UTF-8 at byte 14"),
        "{e}"
    );
    assert!(
        e.contains("tick 'Replace invalid UTF-8 bytes'") && !e.contains("--lossy"),
        "{e}"
    );
    let ok = PrepareParams {
        lossy: true,
        val_frac: 0.0,
        test_frac: 0.0,
        ..params(&[&bad], &out)
    };
    let mut noop = |_| {};
    let r = do_prepare(&ok, StopCondition::none(), &mut noop).unwrap();
    assert_eq!((r.lossy_repaired, r.train.documents), (1, 1));
    assert!(r.summary.ends_with("lossy_repaired=1"), "{}", r.summary);

    // Form problems are caught before anything runs.
    let none = PrepareParams {
        inputs: vec!["  ".into()],
        ..params(&[], &out)
    };
    assert!(do_prepare(&none, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("at least one input"));
    let missing = params(&[&d.join("nope.txt")], &out);
    assert!(do_prepare(&missing, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("does not exist"));
    let dev = params(&[Path::new("/dev/null")], &out);
    assert!(do_prepare(&dev, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("not allowed"));
    let into_file = params(&[&f], &f);
    assert!(do_prepare(&into_file, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("not a directory"));
    let fr = PrepareParams {
        val_frac: 0.6,
        test_frac: 0.6,
        ..params(&[&f], &out)
    };
    assert!(do_prepare(&fr, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("sum to less than 1"));
    // An input that is one of the run's own outputs is refused.
    let own = params(&[&out.join("train.txt")], &out);
    std::fs::write(out.join("train.txt"), "old output").unwrap();
    assert!(do_prepare(&own, StopCondition::none(), &mut noop)
        .unwrap_err()
        .contains("inside --out"));
    let _ = std::fs::remove_dir_all(d);
}
