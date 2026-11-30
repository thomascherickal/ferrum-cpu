use super::*;

pub(in super::super) const BIN: &str = env!("CARGO_BIN_EXE_train_transformer");

pub(in super::super) const VOCAB: f64 = 300.0;

pub(in super::super) const ARCH: [&str; 12] = [
    "--context",
    "16",
    "--embed",
    "16",
    "--heads",
    "2",
    "--blocks",
    "2",
    "--hidden",
    "32",
    "--threads",
    "2",
];

/// A unique temp dir, removed on drop (also when an assertion panics).
pub(in super::super) struct Env {
    pub(in super::super) dir: PathBuf,
}

impl Drop for Env {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(in super::super) fn run_env(envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut c = Command::new(BIN);
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    let o = c.output().unwrap();
    assert!(
        o.status.success(),
        "{args:?} failed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    o
}

pub(in super::super) fn run(args: &[&str]) -> String {
    String::from_utf8(run_env(&[], args).stdout).unwrap()
}

pub(in super::super) fn sha(p: &Path) -> String {
    Sha256::digest(std::fs::read(p).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// About 3.3 KB: 60 short documents over an 18-word vocabulary, from a fixed LCG.
pub(in super::super) fn corpus() -> String {
    let words: Vec<&str> =
        "the cat dog sat ran on a mat log hill and then it saw big small red old"
            .split(' ')
            .collect();
    let mut state = 12345u64;
    let mut next = move |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    let docs: Vec<String> = (0..60)
        .map(|_| {
            let len = 8 + next(7);
            let body: Vec<&str> = (0..len).map(|_| words[next(words.len())]).collect();
            format!("{}.", body.join(" "))
        })
        .collect();
    docs.join("<|endoftext|>")
}
