use super::*;

#[test]
fn a_commit_failure_inside_prepare_removes_every_part_file_and_keeps_old_outputs() {
    let d = tmpdir("commit_fails");
    let input = d.join("in.txt");
    std::fs::write(&input, "alpha one\n<|endoftext|>beta two\n").unwrap();
    let out = d.join("out");
    std::fs::create_dir_all(out.join("manifest.json")).unwrap(); // remove_file cannot delete it
    std::fs::write(out.join("train.txt"), "old train").unwrap();
    let o = opts(vec![input.to_string_lossy().into()], &out);
    let err = prepare(&o, &mut |_| {}).unwrap_err();
    assert!(err.starts_with("cannot remove"), "{err}");
    for n in OUTPUTS {
        assert!(!part(&out, n).exists(), "{n}.part left behind");
    }
    assert_eq!(
        std::fs::read_to_string(out.join("train.txt")).unwrap(),
        "old train"
    );
}

#[test]
fn an_unremovable_old_manifest_is_an_error() {
    let d = tmpdir("manifest_dir");
    std::fs::create_dir(d.join("manifest.json")).unwrap();
    stage(&d, "new");
    let err = commit_outputs(&d, &|f, t| std::fs::rename(f, t)).unwrap_err();
    assert!(err.starts_with("cannot remove"), "{err}");
}

#[test]
fn two_runs_give_byte_identical_outputs() {
    let d = tmpdir("rerun");
    let input = d.join("in.txt");
    std::fs::write(
        &input,
        "alpha one\n<|endoftext|>beta two\n<|endoftext|>gamma three\n",
    )
    .unwrap();
    let out = d.join("out");
    let mut o = opts(vec![input.to_string_lossy().into()], &out);
    o.val_frac = 0.3;
    o.test_frac = 0.3;
    run(&o).unwrap();
    let read = || OUTPUTS.map(|n| std::fs::read(out.join(n)).unwrap());
    let first = read();
    run(&o).unwrap();
    assert_eq!(first, read());
}
