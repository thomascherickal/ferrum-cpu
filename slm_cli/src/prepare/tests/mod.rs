use super::*;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_prep_lib_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn opts(inputs: Vec<String>, out: &Path) -> PrepareOptions {
    PrepareOptions {
        inputs,
        out: out.to_string_lossy().into(),
        doc_sep: "<|endoftext|>".into(),
        lossy: false,
        nfkc: false,
        lowercase: false,
        strip_gutenberg: false,
        min_chars: 1,
        max_chars: 0,
        dedup: false,
        val_frac: 0.0,
        test_frac: 0.0,
        seed: 1,
        args: vec![],
        stop: StopCondition::none(),
    }
}

fn run(o: &PrepareOptions) -> Result<PrepareReport, String> {
    prepare(o, &mut |_| {})
}

fn run_with(o: &PrepareOptions, seen: &mut Vec<PrepareProgress>) {
    prepare(o, &mut |p| seen.push(p)).unwrap();
}

/// Four `*.part` files in `d`, as `build` leaves them before the commit.
fn stage(d: &Path, tag: &str) {
    for n in OUTPUTS {
        std::fs::write(part(d, n), format!("{tag} {n}")).unwrap();
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
