use super::*;

pub(in super::super) fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_train_transformer"))
}

pub(in super::super) fn scratch() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("ferrum_gen_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    })
}

/// Train a tiny model once per `name`: `corpus` text, `vocab` 0 = char-level.
pub(in super::super) fn train(name: &str, corpus: &str, vocab: &str, epochs: &str) -> PathBuf {
    let dir = scratch();
    let c = dir.join(format!("{name}.txt"));
    let m = dir.join(format!("{name}.gguf"));
    std::fs::write(&c, corpus).unwrap();
    let st = bin()
        .args(["train", c.to_str().unwrap(), m.to_str().unwrap()])
        .args(["--context", "8", "--embed", "16", "--heads", "2"])
        .args(["--blocks", "1", "--hidden", "32", "--epochs", epochs])
        .args(["--vocab", vocab])
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    m
}

pub(in super::super) fn tiny_model() -> &'static Path {
    static M: OnceLock<PathBuf> = OnceLock::new();
    M.get_or_init(|| {
        let text = "the cat sat on the mat. the dog sat on the log. ".repeat(40);
        train("bpe", &text, "270", "2")
    })
}

pub(in super::super) fn out(o: Output) -> String {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

pub(in super::super) fn generate_on(model: &Path, seed: &str, extra: &[&str]) -> Output {
    bin()
        .args(["generate", model.to_str().unwrap(), seed, "--temp", "0"])
        .args(extra)
        .output()
        .unwrap()
}

pub(in super::super) fn generate(extra: &[&str]) -> String {
    out(generate_on(tiny_model(), "the cat", extra))
}

// ── train --quant and info (Phase 1A Task 3) ─────────────────────────────────
pub(in super::super) fn train_quant(
    name: &str,
    quant: &[&str],
    extra: &[&str],
) -> (PathBuf, Output) {
    let dir = scratch();
    let c = dir.join(format!("{name}.txt"));
    std::fs::write(&c, "the cat sat on the mat. ".repeat(60)).unwrap();
    let m = dir.join(format!("{name}.gguf"));
    let o = bin()
        .args(["train", c.to_str().unwrap(), m.to_str().unwrap()])
        .args(["--context", "8", "--embed", "16", "--heads", "2"])
        .args(["--blocks", "1", "--hidden", "32", "--epochs", "1"])
        .args(["--vocab", "270"])
        .args(quant)
        .args(extra)
        .output()
        .unwrap();
    (m, o)
}

pub(in super::super) fn info(model: &Path) -> String {
    out(bin()
        .args(["info", model.to_str().unwrap()])
        .output()
        .unwrap())
}

pub(in super::super) fn line<'a>(text: &'a str, key: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key:?} line in {text}"))
        .trim_start_matches([' ', ':'])
}
