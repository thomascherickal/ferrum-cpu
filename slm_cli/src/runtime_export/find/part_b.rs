use super::*;

pub(super) fn find_tool_in(
    flag: Option<&str>,
    env_val: Option<&str>,
    env: &str,
    path_var: Option<&OsStr>,
    name: &str,
    fallback: Option<PathBuf>,
) -> Result<PathBuf, String> {
    if let Some(f) = flag {
        let p = PathBuf::from(f);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("--bin '{f}' does not exist or is not a file"));
    }
    let from_env = env_val.map(PathBuf::from);
    let from_path = path_var.and_then(|p| scan_path(p, name, cfg!(windows)));
    let candidates = [from_env.clone(), from_path, fallback.clone()];
    if let Some(found) = candidates.iter().flatten().find(|c| c.is_file()) {
        return Ok(found.clone());
    }
    let show = |p: &Option<PathBuf>| {
        p.as_ref()
            .map_or("not set".into(), |p| p.display().to_string())
    };
    Err(format!(
        "cannot find '{name}'. Checked: (1) --bin: not set; (2) ${env}: {}; (3) PATH; (4) \
         default location: {}",
        show(&from_env),
        show(&fallback)
    ))
}

pub(in super::super) fn home_fallback(rel: &str) -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| Path::new(&h).join(rel))
}

/// Run a tool; returns (success, stdout+stderr).
pub(in super::super) fn run_tool(bin: &Path, args: &[&OsStr]) -> Result<(bool, String), String> {
    // ETXTBSY (26): the file is momentarily open for writing (e.g. another thread just wrote
    // it and a concurrent fork still holds the descriptor); retry briefly instead of failing.
    let mut tries = 0;
    let out = loop {
        match Command::new(bin).args(args).output() {
            Err(e) if e.raw_os_error() == Some(26) && tries < 40 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            r => break r.map_err(|e| format!("cannot run {}: {e}", bin.display()))?,
        }
    };
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    Ok((out.status.success(), text))
}

/// A command line for display: `tool arg ...`, arguments with spaces or quotes in double quotes.
pub(in super::super) fn show_command(tool: &Path, args: &[&OsStr]) -> String {
    std::iter::once(tool.as_os_str())
        .chain(args.iter().copied())
        .map(|a| {
            let a = a.to_string_lossy();
            if a.is_empty() || a.contains([' ', '"', '\'', '\t']) {
                format!("\"{}\"", a.replace('"', "\\\""))
            } else {
                a.into_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
