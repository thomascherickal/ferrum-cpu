use super::*;

/// Text llama.cpp generates after `prompt` (greedy, `n` tokens). Its async logger sometimes
/// drops the tail of tiny models' output, so take the longest of a few runs.
pub(in super::super) fn llama_complete(dir: &Path, model: &Path, prompt: &str, n: usize) -> String {
    let out_file = model.with_extension("out.txt");
    let run = || {
        let st = std::process::Command::new(dir.join("llama-completion"))
            .args(["-m", model.to_str().unwrap(), "-p", prompt, "-n"])
            .arg(n.to_string())
            .args(["--temp", "0", "-no-cnv", "--no-warmup"])
            .stdin(std::process::Stdio::null())
            .stdout(std::fs::File::create(&out_file).unwrap())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(st.success(), "llama-completion failed on {model:?}");
        std::fs::read_to_string(&out_file).unwrap()
    };
    // Up to 5 runs, stopping at the first that printed more than the echoed prompt (a dropped
    // tail seen on 2026-11-07 hit both of two runs in about 1 of 4 suite runs).
    let mut text = run();
    for _ in 1..5 {
        if text.len() > prompt.len() + "[end of text]".len() {
            break;
        }
        let again = run();
        if again.len() > text.len() {
            text = again;
        }
    }
    text.replace("[end of text]", "")
        .strip_prefix(prompt)
        .unwrap_or_else(|| panic!("llama output does not echo the prompt: {text:?}"))
        .to_string()
}

/// One side must be a prefix of the other (the shorter may have lost its tail), and the
/// llama.cpp side must have printed something.
pub(in super::super) fn assert_prefix_compatible(llama: &str, ferrum: &str) {
    assert!(!llama.trim().is_empty(), "llama.cpp generated nothing");
    let (a, b) = (llama.trim_end(), ferrum.trim_end());
    assert!(
        b.starts_with(a) || a.starts_with(b),
        "llama.cpp {a:?} vs Ferrum {b:?}"
    );
}

// ---- scripts/verify_runtimes.sh ----
#[cfg(target_os = "linux")] // drives scripts/verify_runtimes.sh via bash + /usr/bin tools; Linux only
pub(in super::super) fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/verify_runtimes.sh")
}

/// Run the script with a clean, hermetic environment: `HOME` is an empty dir and `PATH` holds
/// only symlinks to the handful of utilities the script needs (so no real LM Studio /
/// llama.cpp is found unless the test provides one). Returns (exit code, stdout + stderr).
#[cfg(target_os = "linux")]
pub(in super::super) fn run_script(
    work: &Path,
    args: &[&Path],
    envs: &[(&str, &str)],
) -> (i32, String) {
    let bin = work.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    for t in [
        "bash", "python3", "mktemp", "realpath", "dirname", "basename", "seq", "rm", "rmdir",
        "cat", "sleep", "kill", "curl", "sed",
    ] {
        let found = ["/usr/bin", "/bin"]
            .iter()
            .map(|d| Path::new(d).join(t))
            .find(|p| p.exists());
        if let Some(src) = found {
            let _ = std::os::unix::fs::symlink(src, bin.join(t));
        }
    }
    let home = work.join("home");
    std::fs::create_dir_all(&home).unwrap();
    let out = std::process::Command::new(bin.join("bash"))
        .arg(script())
        .args(args)
        .env_clear()
        .env("PATH", &bin)
        .env("HOME", &home)
        .envs(envs.iter().copied())
        .output()
        .unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    (out.status.code().unwrap(), text)
}
