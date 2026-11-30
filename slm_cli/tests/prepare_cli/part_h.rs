use super::*;

#[test]
fn too_long_nfkc_lowercase_gutenberg_and_no_dedup() {
    let raw = "junk\n*** START OF THE BOOK ***\nHello \u{FB01}ne WORLD\n*** END OF THE BOOK ***\nfooter\n\
               <|endoftext|>\n*** START OF X ***\nHello \u{FB01}ne WORLD\n*** END OF X ***\n\
               <|endoftext|>\nthis document is much too long for the cap";
    let (ok, log, d, m) = prep_sep(
        "flags",
        raw.as_bytes(),
        "<|endoftext|>",
        &[
            "--strip-gutenberg",
            "--nfkc",
            "--lowercase",
            "--max-chars",
            "20",
        ],
    );
    assert!(ok, "{log}");
    assert_eq!(d, strs(&["hello fine world", "hello fine world"]));
    assert_eq!(m["rejected"]["too_long"], 1);
    assert_eq!(m["rejected"]["duplicate"], 0, "dedup is opt-in");
    let (_, _, d, m) = prep_sep(
        "flags2",
        raw.as_bytes(),
        "<|endoftext|>",
        &[
            "--strip-gutenberg",
            "--nfkc",
            "--lowercase",
            "--max-chars",
            "20",
            "--dedup",
        ],
    );
    assert_eq!(d, strs(&["hello fine world"]));
    assert_eq!(m["rejected"]["duplicate"], 1);
}

#[test]
fn directory_walk_skips_hidden_and_recurses() {
    let d = tmp("hidden");
    let inp = d.join("in");
    std::fs::create_dir_all(inp.join("sub")).unwrap();
    std::fs::create_dir_all(inp.join(".git")).unwrap();
    std::fs::write(inp.join("sub/deep.txt"), "deep document").unwrap();
    std::fs::write(inp.join(".hidden"), "hidden document").unwrap();
    std::fs::write(inp.join(".git/obj"), "git document").unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        inp.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ]);
    assert!(ok, "{log}");
    assert_eq!(
        docs(&out.join("train.txt")),
        vec!["deep document".to_string()]
    );
}
