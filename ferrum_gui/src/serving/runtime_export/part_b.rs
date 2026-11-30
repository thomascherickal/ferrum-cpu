use super::*;

pub(super) fn base(p: &RuntimeParams) -> RuntimeResult {
    RuntimeResult {
        target: p.target,
        ran: false,
        modelfile: None,
        commands: Vec::new(),
        tool: None,
        tool_error: None,
        written: None,
        output: String::new(),
        key: None,
        summary: String::new(),
    }
}

/// Show which tool was found, or why none was.
pub(super) fn record_tool(r: &mut RuntimeResult, tool: Result<std::path::PathBuf, String>) {
    match tool {
        Ok(t) => r.tool = Some(t.to_string_lossy().into_owned()),
        Err(e) => r.tool_error = Some(e),
    }
}

/// What would run, without running it. Reads the model header and looks the tool up.
pub(crate) fn do_preview(p: &RuntimeParams) -> Result<RuntimeResult, String> {
    let (model, bin, name) = checked(p)?;
    let pv = match p.target {
        Target::Ollama => rx::ollama_preview(&model, &name, bin.as_deref())?,
        Target::Lmstudio => rx::lmstudio_preview(&model, &name, bin.as_deref())?,
    };
    let mut r = base(p);
    r.modelfile = pv.modelfile;
    r.commands = pv.commands;
    record_tool(&mut r, pv.tool);
    r.summary = "nothing was run".into();
    Ok(r)
}

/// The testable core of [`export_to_runtime`]: the real export, or the Modelfile only.
pub(crate) fn do_export(
    p: &RuntimeParams,
    cancelled: &dyn Fn() -> bool,
) -> Result<RuntimeResult, String> {
    let (model, bin, name) = checked(p)?;
    let mut r = base(p);
    match p.target {
        Target::Ollama if !p.modelfile_out.trim().is_empty() => {
            let out = p.modelfile_out.trim();
            let text = rx::write_modelfile(&model, Path::new(out))?;
            r.commands = vec![format!("ollama create {name} -f \"{out}\"")];
            r.modelfile = Some(text);
            r.written = Some(out.to_string());
            r.summary = format!("wrote {out}; nothing was run");
        }
        Target::Ollama => {
            let run = rx::ollama_run(&model, &name, bin.as_deref(), cancelled)?;
            r.ran = true;
            r.modelfile = Some(run.modelfile);
            r.commands = vec![run.command];
            r.output = run.output;
            r.summary = format!("exported to Ollama as '{name}'  (try: ollama run {name})");
        }
        Target::Lmstudio => {
            let run = rx::lmstudio_run(&model, &name, bin.as_deref(), cancelled)?;
            r.ran = true;
            r.summary = format!(
                "imported into LM Studio as modelKey '{}'  (try: lms load {})",
                run.key, run.key
            );
            r.commands = run.commands;
            r.key = Some(run.key);
        }
    }
    Ok(r)
}

/// Show the Modelfile and the command(s) an export would use. Starts nothing.
#[tauri::command]
pub async fn preview_runtime_export(params: RuntimeParams) -> Result<RuntimeResult, CmdError> {
    crate::infra::error::blocking(move || do_preview(&params)).await
}

/// Run `export-ollama` / `export-lmstudio` (or write the Modelfile only). One at a time;
/// `cancel_job("runtime_export")` is honoured before a tool starts and while LM Studio's
/// listing is awaited, but not inside a running `ollama create`.
#[tauri::command]
pub async fn export_to_runtime(
    state: State<'_, AppState>,
    params: RuntimeParams,
) -> Result<RuntimeResult, CmdError> {
    let job = state.jobs.start(Job::RuntimeExport)?;
    crate::infra::error::blocking(move || do_export(&params, &|| job.cancelled())).await
}
