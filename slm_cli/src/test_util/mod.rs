//! Helpers shared by the subcommand modules' unit tests.

use crate::args::{spec_for, Args};

/// The integration tests' synthetic tiny-llama GGUF builder, reused as the stub model of the
/// subcommand modules' unit tests (as `slm_server/src/test_util/mod.rs` does).
#[path = "../../tests/common/mod.rs"]
pub(crate) mod test_fixtures;

/// `raw` parsed exactly as `train_transformer <cmd> raw...` would parse it.
pub(crate) fn args(cmd: &str, raw: &[&str]) -> Args {
    let raw: Vec<String> = raw.iter().map(|s| s.to_string()).collect();
    Args::parse_for(cmd, &raw, spec_for(cmd).unwrap()).unwrap()
}

/// The error text of a command that must fail.
pub(crate) fn err<T>(r: Result<T, Box<dyn std::error::Error>>) -> String {
    r.err().map(|e| e.to_string()).unwrap_or_default()
}

/// A fresh scratch directory under the system temp dir, removed on drop.
pub(crate) struct Tmp(std::path::PathBuf);

impl Tmp {
    pub(crate) fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("ferrum_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
    /// The path of `name` inside the directory.
    pub(crate) fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
    /// Write `bytes` to `name` and return its path.
    pub(crate) fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> String {
        let p = self.path(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

/// The flags of a micro model (context 8, embed 8, one block, one epoch, characters): the
/// smallest model `train` builds, the stub for the commands that need a Ferrum model.
pub(crate) const MICRO: [&str; 18] = [
    "--context",
    "8",
    "--embed",
    "8",
    "--heads",
    "2",
    "--blocks",
    "1",
    "--hidden",
    "16",
    "--epochs",
    "1",
    "--vocab",
    "0",
    "--threads",
    "1",
    "--seed",
    "1",
];

/// Train the micro model on a short corpus into `t/name` and return its path.
pub(crate) fn micro_model(t: &Tmp, name: &str) -> String {
    let corpus = t.write(&format!("{name}.txt"), "abc abd abe ".repeat(8));
    let model = t.path(name);
    let mut raw = vec![corpus.as_str(), model.as_str()];
    raw.extend_from_slice(&MICRO);
    crate::train::cmd_train(&args("train", &raw)).unwrap();
    model
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

mod tests;
