use super::*;

/// A fake llama.cpp dir whose `llama-completion` echoes the prompt plus ` mat`.
#[cfg(target_os = "linux")]
pub(in super::super) fn fake_llama(work: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let d = work.join("llama");
    std::fs::create_dir_all(&d).unwrap();
    let exe = d.join("llama-completion");
    std::fs::write(
        &exe,
        "#!/bin/bash\nwhile [ $# -gt 0 ]; do [ \"$1\" = -p ] && p=$2; shift; done\nprintf '%s mat\\n' \"$p\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
    d
}
