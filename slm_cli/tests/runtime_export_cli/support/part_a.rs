use super::*;

pub(in super::super) const DEV: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../.ferrum-dev");

pub(in super::super) const PROMPT: &str = "Hello, my name is";

pub(in super::super) const N: usize = 8;

/// One lock for everything that touches LM Studio or its port (threads and processes).
pub(in super::super) fn serial() -> common::RuntimeLock {
    common::runtime_lock()
}

pub(in super::super) fn gpt2_path() -> PathBuf {
    std::env::var_os("FERRUM_TEST_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(DEV).join("gpt2gguf/gpt2-q8_0.gguf"))
}

pub(in super::super) fn gpt2() -> PathBuf {
    let p = gpt2_path();
    assert!(p.is_file(), "missing test model {}", p.display());
    p
}

/// The GPT-2 test model, or `None` (a skip) when it is absent and runtimes are not required.
pub(in super::super) fn gpt2_or_skip() -> Option<PathBuf> {
    let p = gpt2_path();
    let found = if p.is_file() {
        Ok(p)
    } else {
        Err(format!(
            "missing test model {}: put llama.cpp's GPT-2 124M Q8_0 GGUF there or point \
             FERRUM_TEST_GGUF at a gpt2 GGUF file (the LM Studio test also needs a real LM \
             Studio install: `lms`, its daemon and ~/.lmstudio)",
            p.display()
        ))
    };
    require_or_skip(found)
}

pub(in super::super) fn exporter(args: &[&str], envs: &[(&str, &str)]) -> (bool, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_train_transformer"));
    c.args(args);
    for (k, v) in envs {
        c.env(k, v);
    }
    let out = c.output().expect("spawn train_transformer");
    let text =
        String::from_utf8_lossy(&out.stderr).to_string() + &String::from_utf8_lossy(&out.stdout);
    (out.status.success(), text)
}

/// llama.cpp's greedy continuation of `PROMPT` (the reference both runtimes must match).
pub(in super::super) fn llama_reference(model: &Path) -> Option<String> {
    llama_reference_n(model, N)
}

pub(in super::super) fn llama_reference_n(model: &Path, n: usize) -> Option<String> {
    let bin = require_or_skip(tool(
        "FERRUM_LLAMA_COMPLETION",
        "llama-completion",
        ".local/opt/llama.cpp-b11521/llama-completion",
    ))?;
    let out = Command::new(bin)
        .args([
            "-m",
            model.to_str().unwrap(),
            "-p",
            PROMPT,
            "-n",
            &n.to_string(),
        ])
        .args(["--temp", "0", "-no-cnv", "--no-warmup"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .expect("run llama-completion");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let rest = text
        .strip_prefix(PROMPT)
        .unwrap_or_else(|| panic!("llama output {text:?}"));
    assert!(!rest.trim().is_empty(), "llama.cpp produced nothing");
    Some(rest.to_string())
}

/// LM Studio's engines disagree on whether `max_tokens` counts the first generated token
/// (older builds returned `max_tokens - 1` visible tokens, newer ones return `max_tokens`),
/// so a completion is correct if it equals llama.cpp's greedy output for either length.
pub(in super::super) fn matches_any_reference(got: &str, refs: &[&str]) -> bool {
    !got.trim().is_empty() && refs.iter().any(|r| got.trim_end() == r.trim_end())
}
