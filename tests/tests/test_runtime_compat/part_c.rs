use super::*;

#[cfg(target_os = "linux")]
#[test]
fn verify_script_skips_or_fails_missing_lm_studio_and_never_runs_ollama() {
    let work = tmp("script_tools");
    let model = work.join("m.gguf");
    std::fs::write(&model, b"GGUF").unwrap();
    let llama = fake_llama(&work);
    let l = llama.to_str().unwrap();
    // A fake `ollama` on FERRUM_OLLAMA that leaves a marker if anything ever runs it.
    let marker = work.join("ollama-ran");
    let fake = work.join("ollama");
    std::fs::write(
        &fake,
        format!("#!/bin/bash\necho ran > '{}'\n", marker.display()),
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let f = fake.to_str().unwrap();
    // Reference present, LM Studio absent, not required: skip, exit 0.
    let (code, text) = run_script(
        &work,
        &[&model],
        &[("FERRUM_LLAMA_BIN", l), ("FERRUM_OLLAMA", f)],
    );
    assert_eq!(code, 0, "{text}");
    assert!(text.contains("llama.cpp: "), "{text}");
    assert!(text.contains("SKIP lms"), "{text}");
    assert!(text.trim_end().ends_with("OK"), "{text}");
    // Required: the missing LM Studio fails ...
    let req = [
        ("FERRUM_LLAMA_BIN", l),
        ("FERRUM_REQUIRE_RUNTIMES", "1"),
        ("FERRUM_OLLAMA", f),
    ];
    let (code, text) = run_script(&work, &[&model], &req);
    assert_eq!(code, 1, "{text}");
    assert!(text.contains("FAIL lms"), "{text}");
    // ... unless FERRUM_SKIP_LMSTUDIO=1 exempts it (the CI setting): then nothing is missing.
    let req_skip = [req[0], req[1], req[2], ("FERRUM_SKIP_LMSTUDIO", "1")];
    let (code, text) = run_script(&work, &[&model], &req_skip);
    assert_eq!(code, 0, "{text}");
    assert!(
        text.contains("SKIP lm-studio") && !text.contains("FAIL"),
        "{text}"
    );
    assert!(!text.to_lowercase().contains("ollama"), "{text}");
    assert!(!marker.exists(), "verify_runtimes.sh ran ollama");
    let _ = std::fs::remove_dir_all(&work);
}

/// LM Studio produces what llama.cpp produces for a Ferrum F32 GGUF (plan G5). Needs
/// the real tools, so it runs only with `FERRUM_VERIFY_RUNTIMES=1`; the script itself honours
/// `FERRUM_REQUIRE_RUNTIMES` and `FERRUM_SKIP_LMSTUDIO`.
#[cfg(target_os = "linux")]
#[test]
fn lm_studio_runs_ferrum_gguf() {
    if std::env::var("FERRUM_VERIFY_RUNTIMES").ok().as_deref() != Some("1") {
        eprintln!("skip: set FERRUM_VERIFY_RUNTIMES=1 to run scripts/verify_runtimes.sh");
        return;
    }
    let Some(dir) = llama_dir() else { return };
    let slm = tiny_model();
    let work = tmp("verify");
    let f = work.join("m.gguf");
    std::fs::write(&f, slm.to_bytes().unwrap()).unwrap();
    let out = std::process::Command::new("bash")
        .arg(script())
        .arg(&f)
        .env("FERRUM_LLAMA_BIN", &dir)
        .output()
        .unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    eprintln!("{text}");
    assert!(out.status.success(), "verify_runtimes.sh failed:\n{text}");
    assert!(text.contains("verify_runtimes: OK"), "{text}");
    let _ = std::fs::remove_dir_all(&work);
}
