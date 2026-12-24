use super::*;

pub(super) fn validate_ollama_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.starts_with('-')
        || name.contains("..")
        || name.contains('\\')
        || name.chars().any(char::is_control)
    {
        return Err(format!("invalid Ollama model name '{name}'"));
    }
    Ok(())
}

/// `ollama create <name> -f <Modelfile>` for `model`. `cancelled` is polled once, before the tool
/// starts (a running `ollama create` cannot be interrupted).
pub fn ollama_run(
    model: &Path,
    name: &str,
    bin: Option<&str>,
    cancelled: &dyn Fn() -> bool,
) -> Result<OllamaRun, String> {
    validate_ollama_name(name)?;
    let modelfile = modelfile_for(model)?;
    let tool = ollama_tool(bin)?;
    if cancelled() {
        return Err(CANCELLED.into());
    }
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = loop {
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("ferrum_modelfile_{}_{n}", std::process::id()));
        match std::fs::create_dir(&d) {
            Ok(()) => break d,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return path_err(Err(e), &d),
        }
    };
    let mf = dir.join(format!("{}.Modelfile", name.replace('/', "_")));
    path_err(std::fs::write(&mf, &modelfile), &mf)?;
    let args: [&OsStr; 4] = [
        "create".as_ref(),
        name.as_ref(),
        "-f".as_ref(),
        mf.as_os_str(),
    ];
    let command = show_command(&tool, &args);
    let res = run_tool(&tool, &args);
    let _ = std::fs::remove_dir_all(&dir);
    let (ok, text) = res?;
    if ok {
        return Ok(OllamaRun {
            modelfile,
            command,
            output: text,
        });
    }
    let hint = if text.contains("connect") || text.contains("refused") {
        "\nthe Ollama server is not running: start it with `ollama serve`"
    } else {
        ""
    };
    Err(format!(
        "`ollama create {name}` failed:\n{}{hint}",
        text.trim()
    ))
}

pub fn cmd_export_ollama(
    positional: &[String],
    bin: Option<&str>,
    modelfile_only: Option<&str>,
) -> Result<(), String> {
    let [model, name] = positional else {
        return Err(USAGE_OLLAMA.into());
    };
    if let Some(out) = modelfile_only {
        write_modelfile(Path::new(model), Path::new(out))?;
        println!("wrote {out}");
        return Ok(());
    }
    export_ollama(Path::new(model), name, bin)?;
    println!("exported to Ollama as '{name}'  (try: ollama run {name})");
    Ok(())
}
