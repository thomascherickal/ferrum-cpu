use super::*;

/// The CLI flags that mean `p` (what the manifest records as `args`).
pub(crate) fn cli_args(p: &PrepareParams) -> Vec<String> {
    let mut a = Vec::new();
    for i in &p.inputs {
        a.extend(["--input".to_string(), i.clone()]);
    }
    a.extend(["--out".to_string(), p.out_dir.clone()]);
    if p.doc_sep != DOC_SEP {
        a.extend(["--doc-sep".to_string(), p.doc_sep.clone()]);
    }
    for (on, flag) in [
        (p.lossy, "--lossy"),
        (p.nfkc, "--nfkc"),
        (p.lowercase, "--lowercase"),
        (p.strip_gutenberg, "--strip-gutenberg"),
    ] {
        if on {
            a.push(flag.to_string());
        }
    }
    for (flag, v) in [
        ("--min-chars", p.min_chars.to_string()),
        ("--max-chars", p.max_chars.to_string()),
    ] {
        a.extend([flag.to_string(), v]);
    }
    if p.dedup {
        a.push("--dedup".to_string());
    }
    for (flag, v) in [
        ("--val-frac", p.val_frac.to_string()),
        ("--test-frac", p.test_frac.to_string()),
        ("--seed", p.seed.to_string()),
    ] {
        a.extend([flag.to_string(), v]);
    }
    a
}

/// Check the paths and turn the form into library options.
pub(super) fn options(p: &PrepareParams, stop: StopCondition) -> Result<PrepareOptions, String> {
    let inputs: Vec<String> = p
        .inputs
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if inputs.is_empty() {
        return Err("add at least one input file or folder".into());
    }
    for i in &inputs {
        checked_input("input", i)?;
    }
    checked_dir("output folder", &p.out_dir)?;
    let p = PrepareParams {
        inputs,
        out_dir: p.out_dir.trim().to_string(),
        ..p.clone()
    };
    Ok(PrepareOptions {
        args: cli_args(&p),
        inputs: p.inputs,
        out: p.out_dir,
        doc_sep: p.doc_sep,
        lossy: p.lossy,
        nfkc: p.nfkc,
        lowercase: p.lowercase,
        strip_gutenberg: p.strip_gutenberg,
        min_chars: p.min_chars,
        max_chars: p.max_chars,
        dedup: p.dedup,
        val_frac: p.val_frac,
        test_frac: p.test_frac,
        seed: p.seed,
        stop,
    })
}

/// The CLI's "pass --lossy" advice names a flag the GUI does not have.
pub(super) fn gui_wording(e: String) -> String {
    e.replace(
        "(pass --lossy to replace invalid bytes)",
        "(tick 'Replace invalid UTF-8 bytes' to repair them instead)",
    )
    .replace(
        "--val-frac and --test-frac",
        "the validation and test fractions",
    )
    .replace("use --doc-sep", "change the document separator")
}
