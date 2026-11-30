use super::*;

pub fn path_err<T>(res: std::io::Result<T>, p: &Path) -> Result<T, String> {
    match res {
        Ok(v) => Ok(v),
        Err(e) => Err(format!("{}: {e}", p.display())),
    }
}

pub struct GgufSummary {
    pub context_len: u32,
}

pub(super) const BPE_FIX: &str = "retrain with a BPE vocabulary (`train ... --vocab 1024`; \
                       `--vocab 0` is character-level) to get a 'gpt2' GGUF";

pub(super) fn not_runnable(path: &str, arch: &str) -> String {
    let arch = if arch.is_empty() { "?" } else { arch };
    if arch == "llama" {
        return format!(
            "{path}: architecture 'llama': Ferrum exports only its own gpt2 models; for a llama \
             GGUF write a Modelfile by hand (Manual 9.5)"
        );
    }
    format!(
        "{path}: architecture '{arch}' is not runnable in llama.cpp (Ollama / LM Studio run only \
         'gpt2' GGUF files; character-level, generic and tabular Ferrum models have no \
         llama.cpp architecture). To run a Ferrum SLM there, {BPE_FIX}"
    )
}

/// One-line warning for a freshly written model file that llama.cpp / Ollama /
/// LM Studio cannot load (any architecture but `gpt2`); `None` when it is fine
/// or unreadable (the caller's own reload check reports that).
pub fn plain_gguf_warning(path: &Path) -> Option<String> {
    let g = Gguf::open(&path.to_string_lossy()).ok()?;
    let arch = g.architecture().unwrap_or("");
    (arch != "gpt2").then(|| {
        format!(
            "warning: {} is a plain Ferrum GGUF (architecture '{arch}'): only Ferrum can load it, \
             not llama.cpp / Ollama / LM Studio; {BPE_FIX}",
            path.display()
        )
    })
}

/// Errors unless `path` is a runnable (gpt2-architecture) GGUF file.
pub fn runnable_summary(path: &Path) -> Result<GgufSummary, String> {
    let p = path.to_string_lossy();
    let g = Gguf::open(&p).map_err(|e| format!("cannot read GGUF {p}: {e}"))?;
    let arch = g.architecture().unwrap_or("").to_string();
    if arch != "gpt2" {
        return Err(not_runnable(&p, &arch));
    }
    let context_len = g
        .meta("gpt2.context_length")
        .and_then(|v| v.as_usize())
        .ok_or_else(|| format!("{p}: missing gpt2.context_length"))? as u32;
    Ok(GgufSummary { context_len })
}

/// Tool lookup order: `--bin` flag, env var, `PATH`, default install location.
pub fn find_tool(
    flag: Option<&str>,
    env: &str,
    name: &str,
    fallback: Option<PathBuf>,
) -> Result<PathBuf, String> {
    find_tool_in(
        flag,
        std::env::var(env).ok().as_deref(),
        env,
        std::env::var_os("PATH").as_deref(),
        name,
        fallback,
    )
}

/// File names tried per `PATH` directory: `name`, plus `name.exe` on Windows.
pub(super) fn candidate_names(name: &str, windows: bool) -> Vec<String> {
    let mut v = vec![name.to_string()];
    if windows {
        v.push(format!("{name}.exe"));
    }
    v
}

pub(super) fn scan_path(path_var: &OsStr, name: &str, windows: bool) -> Option<PathBuf> {
    let names = candidate_names(name, windows);
    std::env::split_paths(path_var)
        .flat_map(|d| names.iter().map(move |n| d.join(n)))
        .find(|c| c.is_file())
}
