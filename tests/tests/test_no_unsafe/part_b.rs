use super::*;

#[test]
fn raw_string_prefix_requires_a_token_boundary() {
    // `bar"` is an identifier char then a plain string, not a raw string.
    assert!(unsafe_lines("let s = bar\"unsafe\";").is_empty());
    // A lone `r` identifier is code, and `r#ident` raw identifiers don't start strings.
    assert_eq!(unsafe_lines("let r = 1; unsafe { }"), vec![1]);
    assert_eq!(unsafe_lines("let r#type = 1; unsafe { }"), vec![1]);
}

/// Every package (a directory with a `Cargo.toml`, workspace member or not)
/// must `#![forbid(unsafe_code)]` at each of its crate roots. `forbid` rather
/// than `deny`: a `deny` can be overridden by a local `#[allow]`.
#[test]
fn every_crate_root_forbids_unsafe_code() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut found = Vec::new();
    for e in std::fs::read_dir(root).unwrap() {
        let dir = e.unwrap().path();
        if dir.join("Cargo.toml").is_file() && dir.file_name().unwrap() != "target" {
            found.extend(crate_roots(&dir));
        }
    }
    assert!(
        found.len() >= 9,
        "found only {} crate roots: {found:?}",
        found.len()
    );
    for path in found {
        let code = blank_non_code(&std::fs::read_to_string(&path).unwrap());
        assert!(
            code.contains("#![forbid(unsafe_code)]"),
            "{} lacks #![forbid(unsafe_code)]",
            path.display()
        );
    }
}

#[test]
fn crate_roots_lists_lib_main_build_and_dirs() {
    let tmp =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("ferrum_roots_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    for d in ["src/bin", "benches"] {
        std::fs::create_dir_all(tmp.join(d)).unwrap();
    }
    for f in [
        "src/lib.rs",
        "build.rs",
        "src/bin/x.rs",
        "benches/b.rs",
        "benches/notes.txt",
    ] {
        std::fs::write(tmp.join(f), "").unwrap();
    }
    let names: Vec<String> = crate_roots(&tmp)
        .iter()
        .map(|p| {
            p.strip_prefix(&tmp)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    assert_eq!(
        names,
        ["benches/b.rs", "build.rs", "src/bin/x.rs", "src/lib.rs"]
    );
    std::fs::remove_dir_all(&tmp).unwrap();
}
