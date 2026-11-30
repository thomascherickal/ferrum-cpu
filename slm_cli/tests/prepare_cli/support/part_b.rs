use super::*;

pub(in super::super) fn dir_names(out: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(out)
        .map(|r| {
            r.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

#[cfg(target_os = "linux")] // scripts/fetch.sh needs bash, curl and sha256sum; Linux only
pub(in super::super) fn fetch(url: &str, sha: &str, out: &Path) -> std::process::Output {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../scripts/fetch.sh");
    Command::new("bash")
        .arg(script)
        .args([url, sha, out.to_str().unwrap()])
        .output()
        .unwrap()
}

// ---- adversarial inputs (job 3d/3e) ----
pub(in super::super) fn manifest(out: &Path) -> serde_json::Value {
    serde_json::from_str(&read(&out.join("manifest.json"))).unwrap()
}

pub(in super::super) fn sha_hex(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}
