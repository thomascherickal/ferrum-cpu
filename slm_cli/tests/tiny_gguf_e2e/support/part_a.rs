use super::*;

pub(in super::super) const BIN: &str = env!("CARGO_BIN_EXE_train_transformer");

/// A unique temp dir, removed on drop (also when an assertion panics).
pub(in super::super) struct Tmp(pub(in super::super) PathBuf);

impl Tmp {
    pub(in super::super) fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("ferrum_tiny_gguf_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }

    pub(in super::super) fn s(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(in super::super) fn tt(args: &[&str]) -> Output {
    Command::new(BIN).args(args).output().unwrap()
}

pub(in super::super) fn ok(args: &[&str]) -> String {
    let o = tt(args);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(o.status.success(), "{args:?}: {text}");
    text
}

/// The generated text of a `run-gguf` run: its stdout (status chatter goes to stderr).
pub(in super::super) fn generated(args: &[&str]) -> String {
    let o = tt(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap().trim_end().to_string()
}
