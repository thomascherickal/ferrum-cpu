use super::*;

#[test]
fn flags_in_the_manifest_are_the_equivalent_cli_command() {
    let p = PrepareParams {
        inputs: vec!["a.txt".into(), "d".into()],
        out_dir: "out".into(),
        doc_sep: "\n\n".into(),
        lowercase: true,
        lossy: true,
        max_chars: 500,
        ..params(&[], Path::new("out"))
    };
    let want = "--input a.txt --input d --out out --doc-sep \n\n --lossy --nfkc --lowercase \
                --min-chars 10 --max-chars 500 --dedup --val-frac 0.1 --test-frac 0.1 --seed 7";
    assert_eq!(cli_args(&p).join(" "), want);
    // The default separator is left out, as a CLI user would.
    let q = PrepareParams {
        doc_sep: DOC_SEP.into(),
        lossy: false,
        lowercase: false,
        nfkc: false,
        dedup: false,
        ..p
    };
    assert!(!cli_args(&q).iter().any(|a| a == "--doc-sep"));
}
