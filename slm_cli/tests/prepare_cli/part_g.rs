use super::*;

#[cfg(target_os = "linux")]
#[test]
fn fetch_sh_leaves_nothing_behind_on_failure_and_keeps_good_download() {
    if Command::new("curl").arg("--version").output().is_err() {
        eprintln!("curl absent; skipping");
        return;
    }
    let d = tmp("fetch");
    let out = d.join("sub/data.txt");
    let part = d.join("sub/data.txt.part");
    let r = fetch("http://127.0.0.1:9/x", &"0".repeat(64), &out);
    assert!(!r.status.success());
    assert!(
        !out.exists() && !part.exists(),
        "leftovers after curl failure"
    );
    let src = d.join("src.txt");
    std::fs::write(&src, "hello\n").unwrap();
    let url = format!("file://{}", src.display());
    let r = fetch(&url, &"0".repeat(64), &out);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("sha256 mismatch"));
    assert!(!out.exists() && !part.exists(), "leftovers after mismatch");
    let want = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
    let r = fetch(&url, want, &out);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    assert_eq!(read(&out), "hello\n");
    assert!(!part.exists());
}

#[cfg(target_os = "linux")]
#[test]
fn fetch_sh_removes_partial_file_when_curl_dies_midway() {
    // Fake curl: writes a partial body to the -o target, then fails.
    let d = tmp("fakecurl");
    let bin = d.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::write(
        bin.join("curl"),
        "#!/bin/bash\nwhile [ $# -gt 0 ]; do [ \"$1\" = -o ] && echo partial > \"$2\"; shift; done\nexit 18\n",
    )
    .unwrap();
    std::process::Command::new("chmod")
        .arg("+x")
        .arg(bin.join("curl"))
        .status()
        .unwrap();
    let out = d.join("data.txt");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/fetch.sh");
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    let r = Command::new("bash")
        .arg(script)
        .args(["http://x/y", &"0".repeat(64), out.to_str().unwrap()])
        .env("PATH", path)
        .output()
        .unwrap();
    assert!(!r.status.success());
    assert!(!out.exists());
    assert!(
        !d.join("data.txt.part").exists(),
        "partial download left behind"
    );
}

#[test]
fn bad_fractions_rejected_and_nothing_written() {
    let d = tmp("frac");
    let input = d.join("a.txt");
    std::fs::write(&input, "some document").unwrap();
    let out = d.join("out");
    for (v, t) in [("0.7", "0.4"), ("1.0", "0"), ("-0.1", "0")] {
        let (ok, log) = prepare(&[
            "--input",
            input.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--val-frac",
            v,
            "--test-frac",
            t,
        ]);
        assert!(!ok, "{v} {t}");
        assert!(log.contains("--val-frac"), "{log}");
        assert!(!out.exists(), "output dir created despite bad args");
    }
}
