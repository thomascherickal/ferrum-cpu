use super::*;

pub(in super::super) fn json_string_field(json: &str, key: &str) -> String {
    let pat = format!("\"{key}\":");
    let at = json
        .find(&pat)
        .unwrap_or_else(|| panic!("no {key} in {json}"))
        + pat.len();
    let start = at + json[at..].find('"').unwrap() + 1; // tolerate pretty-printed JSON
    let (mut out, mut it) = (String::new(), json[start..].chars());
    while let Some(c) = it.next() {
        match c {
            '"' => break,
            '\\' => match it.next().unwrap() {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = it.by_ref().take(4).collect();
                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap());
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    out
}

pub(in super::super) fn curl_post(url: &str, body: &str) -> String {
    let out = Command::new("curl")
        .args([
            "-s",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            url,
            "-d",
            body,
        ])
        .output()
        .expect("curl");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

pub(in super::super) fn answers(host: &str) -> bool {
    host.parse().is_ok_and(|a| {
        std::net::TcpStream::connect_timeout(&a, std::time::Duration::from_millis(300)).is_ok()
    })
}

pub(in super::super) fn lms_tool() -> Option<PathBuf> {
    if std::env::var("FERRUM_SKIP_LMSTUDIO").ok().as_deref() == Some("1")
        || std::env::var("FERRUM_REQUIRE_RUNTIMES").ok().as_deref() != Some("1")
    {
        eprintln!("skip: lm-studio (set FERRUM_REQUIRE_RUNTIMES=1 to run against live LM Studio)");
        return None;
    }
    let lms = require_or_skip(tool("FERRUM_LMS", "lms", ".lmstudio/bin/lms"))?;
    let probe = Command::new(&lms).args(["ls", "--json"]).output();
    match probe {
        Ok(out) if out.status.success() => Some(lms),
        Ok(out) => {
            let msg = format!(
                "lms daemon is not reachable ({}): {}",
                lms.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            );
            require_or_skip(Err(msg))
        }
        Err(e) => require_or_skip(Err(format!("cannot run {}: {e}", lms.display()))),
    }
}

/// A path with a space in it, pointing at the model.
/// Removes its directory on drop.
pub(in super::super) struct TmpDir(pub(in super::super) PathBuf);

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(in super::super) fn spaced_link(tag: &str, target: &Path) -> (TmpDir, PathBuf) {
    let dir = std::env::temp_dir().join(format!("ferrum e1 {tag} {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir); // a stale dir from a crashed run would make the link fail with EEXIST
    std::fs::create_dir_all(&dir).unwrap();
    let guard = TmpDir(dir.clone());
    let link = dir.join("gpt2 q8.gguf");
    // A hard link (or, across filesystems, a copy) works everywhere; a symlink needs privileges on Windows.
    std::fs::hard_link(target, &link)
        .or_else(|_| std::fs::copy(target, &link).map(|_| ()))
        .unwrap();
    (guard, link)
}
