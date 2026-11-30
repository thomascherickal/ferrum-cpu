use super::*;

#[test]
fn commit_renames_the_manifest_last() {
    let d = tmpdir("commit_order");
    stage(&d, "new");
    let order = std::cell::RefCell::new(Vec::new());
    commit_outputs(&d, &|from, to| {
        order.borrow_mut().push(to.file_name().unwrap().to_owned());
        std::fs::rename(from, to)
    })
    .unwrap();
    assert_eq!(
        *order.borrow(),
        ["train.txt", "val.txt", "test.txt", "manifest.json"]
    );
    assert_eq!(
        std::fs::read_to_string(d.join("manifest.json")).unwrap(),
        "new manifest.json"
    );
}

#[test]
fn failed_rename_leaves_no_manifest() {
    let d = tmpdir("failed_rename");
    stage(&d, "old");
    commit_outputs(&d, &|f, t| std::fs::rename(f, t)).unwrap();
    stage(&d, "new");
    let calls = std::cell::Cell::new(0);
    let err = commit_outputs(&d, &|from, to| {
        calls.set(calls.get() + 1);
        if calls.get() == 3 {
            Err(std::io::Error::other("obstacle"))
        } else {
            std::fs::rename(from, to)
        }
    })
    .unwrap_err();
    assert!(
        err.contains("cannot rename") && err.contains("obstacle"),
        "{err}"
    );
    assert!(
        !d.join("manifest.json").exists(),
        "stale or partial manifest left"
    );
    // The obstacle is gone: a second commit of the same staged files succeeds.
    stage(&d, "new");
    commit_outputs(&d, &|f, t| std::fs::rename(f, t)).unwrap();
    for n in OUTPUTS {
        assert_eq!(
            std::fs::read_to_string(d.join(n)).unwrap(),
            format!("new {n}")
        );
        assert!(!part(&d, n).exists());
    }
}

#[test]
fn a_failure_on_the_first_rename_does_not_keep_the_previous_manifest() {
    let d = tmpdir("first_fails");
    std::fs::write(d.join("manifest.json"), "previous").unwrap();
    stage(&d, "new");
    let r = commit_outputs(&d, &|_, _| Err(std::io::Error::other("nope")));
    assert!(r.is_err());
    assert!(!d.join("manifest.json").exists());
}

#[test]
fn a_failing_manifest_rename_leaves_no_manifest() {
    let d = tmpdir("manifest_fails");
    stage(&d, "new");
    let r = commit_outputs(&d, &|from, to| {
        if to.ends_with("manifest.json") {
            Err(std::io::Error::other("nope"))
        } else {
            std::fs::rename(from, to)
        }
    });
    assert!(r.is_err());
    assert!(d.join("test.txt").exists() && !d.join("manifest.json").exists());
    // The splits renamed before the failure hold the new data.
    for n in ["train.txt", "val.txt", "test.txt"] {
        assert_eq!(
            std::fs::read_to_string(d.join(n)).unwrap(),
            format!("new {n}")
        );
    }
}
