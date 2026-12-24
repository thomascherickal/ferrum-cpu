use super::*;

#[test]
fn input_may_be_a_file_or_a_folder_but_must_exist() {
    let d = tmp("input");
    let f = d.join("a.txt");
    std::fs::write(&f, "x").unwrap();
    assert!(checked_input("p", d.to_str().unwrap()).is_ok());
    assert!(checked_input("p", f.to_str().unwrap()).is_ok());
    assert!(checked_input("p", d.join("nope").to_str().unwrap())
        .unwrap_err()
        .contains("does not exist"));
    assert!(checked_input("p", "/dev/null")
        .unwrap_err()
        .contains("not allowed"));
    assert!(checked_input("p", "")
        .unwrap_err()
        .contains("provide a path"));
}

#[test]
fn existence_rules() {
    let d = tmp("exist");
    let missing = d.join("missing.txt");
    let m = missing.to_str().unwrap();
    assert!(checked_path("p", m, true)
        .unwrap_err()
        .contains("does not exist"));
    // A new output path in an existing dir, and one whose parents are not yet created.
    assert_eq!(checked_path("p", m, false).unwrap(), missing);
    assert!(checked_path("p", d.join("a/b/c.txt").to_str().unwrap(), false).is_ok());
    // A new download folder is fine.
    assert!(checked_dir("p", d.join("new").to_str().unwrap()).is_ok());
}

#[test]
fn accepts_normal_files_and_relative_paths() {
    let d = tmp("normal");
    let f = d.join("corpus.txt");
    std::fs::write(&f, "hello").unwrap();
    assert_eq!(checked_path("p", f.to_str().unwrap(), true).unwrap(), f);
    // Typed relative paths still work (resolved against the cwd).
    assert!(checked_path("p", "Cargo.toml", true).is_ok());
    assert!(checked_path("p", "out/new.gguf", false).is_ok());
}

#[test]
fn error_names_the_field() {
    assert!(checked_path("model path", "", true)
        .unwrap_err()
        .starts_with("model path:"));
}

#[test]
fn rejects_parent_dir_on_output_and_dangling_forbidden_symlink() {
    let d = tmp("guards");
    let trav = d.join("../out.txt");
    assert!(checked_path("p", trav.to_str().unwrap(), false)
        .unwrap_err()
        .contains("'..'"));
    assert!(checked_dir("p", d.join("../newdir").to_str().unwrap())
        .unwrap_err()
        .contains("'..'"));
    #[cfg(unix)]
    {
        let link = d.join("dangling_proc");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink("/proc/ferrum_no_such_entry", &link).unwrap();
        for must_exist in [false, true] {
            let e = checked_path("p", link.to_str().unwrap(), must_exist).unwrap_err();
            assert!(e.contains("not allowed"), "{must_exist}: {e}");
        }
    }
}
