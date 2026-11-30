use super::*;

/// D4: an empty train split is an error that names the document count and the way out.
#[test]
fn empty_train_split_is_an_error_and_writes_nothing() {
    let d = tmp("emptytrain");
    let one = d.join("corpus.txt");
    std::fs::write(&one, "A paragraph.\n\nAnother paragraph.\n").unwrap();
    let emptyf = d.join("empty.txt");
    std::fs::write(&emptyf, "").unwrap();
    let emptyd = d.join("emptydir");
    std::fs::create_dir_all(&emptyd).unwrap();
    for (input, found) in [
        (&one, "1 documents"),
        (&emptyf, "0 documents"),
        (&emptyd, "0 documents"),
    ] {
        let out = d.join(format!(
            "out_{found}_{}",
            input.file_name().unwrap().to_string_lossy()
        ));
        let (ok, log) = prepare(&[
            "--input",
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--val-frac",
            "0.9999",
            "--test-frac",
            "0", // the hash picks the split of a lone document; send it to val
        ]);
        assert!(!ok, "{log}");
        assert!(
            log.contains(&format!(
                "train split is empty: {found} found, need at least 3"
            )) && log.contains("--doc-sep"),
            "{log}"
        );
        assert!(dir_names(&out).is_empty(), "{:?}", dir_names(&out));
    }
}

/// D22: I/O errors name the path and the operation.
#[cfg(unix)]
#[test]
fn io_errors_name_the_path_and_the_operation() {
    use std::os::unix::fs::PermissionsExt;
    let d = tmp("ioerr");
    let input = d.join("a.txt");
    std::fs::write(&input, stories(20)).unwrap();
    let ro = d.join("ro");
    std::fs::create_dir_all(&ro).unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
    if std::fs::File::create(ro.join("probe")).is_ok() {
        return; // running as root: permissions do not apply
    }
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        ro.to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(
        log.contains(&format!(
            "cannot create {}",
            ro.join("train.txt.part").display()
        )) && log.contains("Permission denied"),
        "{log}"
    );
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        ro.join("sub").to_str().unwrap(),
    ]);
    assert!(!ok);
    assert!(
        log.contains(&format!(
            "cannot create directory {}",
            ro.join("sub").display()
        )),
        "{log}"
    );
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
}
