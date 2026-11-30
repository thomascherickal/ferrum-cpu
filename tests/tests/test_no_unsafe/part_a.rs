use super::*;

#[test]
fn no_unsafe_blocks_or_impls_in_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf();
    let mut bad = Vec::new();
    let mut scanned = 0;
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            if p.is_dir() {
                if !["target", ".git", "node_modules", "gen"].contains(&name.as_str()) {
                    stack.push(p);
                }
            } else if name.ends_with(".rs") && name != "test_no_unsafe.rs" {
                scanned += 1;
                let src = std::fs::read_to_string(&p).unwrap();
                let lines: Vec<&str> = src.lines().collect();
                for n in unsafe_lines(&src) {
                    bad.push(format!("{}:{}: {}", p.display(), n, lines[n - 1].trim()));
                }
            }
        }
    }
    assert!(scanned > 20, "scanner found only {scanned} .rs files");
    assert!(bad.is_empty(), "unsafe code found:\n{}", bad.join("\n"));
}

#[test]
fn flags_real_unsafe() {
    assert_eq!(unsafe_lines("fn f() {\n    unsafe { x() }\n}"), vec![2]);
    assert_eq!(unsafe_lines("unsafe{ x() }"), vec![1]);
    assert_eq!(unsafe_lines("unsafe impl Send for T {}"), vec![1]);
    assert_eq!(unsafe_lines("pub unsafe fn f() {}"), vec![1]);
    assert_eq!(unsafe_lines("let a = 1; unsafe { }\nlet b = 2;"), vec![1]);
    // Code after a closed block comment / string on the same line still counts.
    assert_eq!(unsafe_lines("/* c */ unsafe { }"), vec![1]);
    assert_eq!(unsafe_lines("let s = \"x\"; unsafe { }"), vec![1]);
    assert_eq!(unsafe_lines("let c = 'a'; unsafe { }"), vec![1]);
    assert_eq!(unsafe_lines("fn f<'a>(x: &'a u8) { unsafe { } }"), vec![1]);
}

#[test]
fn ignores_comments() {
    assert!(unsafe_lines("// unsafe { }").is_empty());
    assert!(unsafe_lines("/// no `unsafe` here").is_empty());
    assert!(unsafe_lines("//! and **no `unsafe`**:").is_empty());
    assert!(unsafe_lines("let x = 1; // unsafe {").is_empty());
    assert!(unsafe_lines("/* unsafe { } */").is_empty());
    assert!(unsafe_lines("/* a\n unsafe\n b */ let x = 1;").is_empty());
    assert!(unsafe_lines("/* outer /* nested unsafe */ still unsafe */ let x = 1;").is_empty());
    // A block comment ends: a later line is code again.
    assert_eq!(unsafe_lines("/* a\n b */\nunsafe { }"), vec![3]);
}

#[test]
fn ignores_strings_and_chars() {
    assert!(unsafe_lines("let s = \"unsafe { }\";").is_empty());
    assert!(unsafe_lines("let s = \"a \\\" unsafe \\\" b\";").is_empty());
    assert!(unsafe_lines("let s = \"line1\nunsafe line2\";").is_empty());
    assert!(unsafe_lines("let s = r\"unsafe\";").is_empty());
    assert!(unsafe_lines("let s = r#\"say \"unsafe\" // x\"#;").is_empty());
    assert!(unsafe_lines("let s = r##\"a \"# unsafe \"##;").is_empty());
    assert!(unsafe_lines("let s = \"// not a comment\"; let t = 1;").is_empty());
    assert!(unsafe_lines("let c = '\"'; let t = 1;").is_empty());
    assert!(unsafe_lines("let c = '\\'';").is_empty());
    assert!(unsafe_lines("let c = '\\u{1F600}';").is_empty());
    // A quote char literal must not open a string that swallows later code.
    assert_eq!(unsafe_lines("let c = '\"';\nunsafe { }"), vec![2]);
}

#[test]
fn ignores_identifiers_containing_the_word() {
    assert!(unsafe_lines("#![forbid(unsafe_code)]").is_empty());
    assert!(unsafe_lines("#![deny(unsafe_code)]").is_empty());
    assert!(unsafe_lines("let not_unsafe = 1; let unsafely = 2;").is_empty());
    assert!(unsafe_lines("").is_empty());
}

/// Regression (deferred minor): `br"..."` / `cr"..."` raw strings were scanned
/// as an identifier followed by an ESCAPING plain string, so a trailing
/// backslash swallowed the closing quote and the following code.
#[test]
fn byte_and_c_raw_strings_are_blanked() {
    assert!(unsafe_lines("let s = br\"unsafe\";").is_empty());
    assert!(unsafe_lines("let s = br#\"say \"unsafe\"\"#;").is_empty());
    assert!(unsafe_lines("let s = cr\"unsafe\";").is_empty());
    // A raw string ending in a backslash must close at its quote.
    assert_eq!(unsafe_lines("let s = br\"a\\\";\nunsafe { }"), vec![2]);
    assert_eq!(unsafe_lines("let s = r\"a\\\";\nunsafe { }"), vec![2]);
    // `b`/`c` that end an identifier are still not a literal prefix.
    assert!(unsafe_lines("let s = ab\"unsafe\";").is_empty());
    assert_eq!(unsafe_lines("let ab = cr; unsafe { }"), vec![1]);
}
