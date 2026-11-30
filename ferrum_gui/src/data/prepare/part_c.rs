use super::*;

pub(super) fn split(manifest: &serde_json::Value, name: &str) -> SplitSummary {
    let o = &manifest["outputs"][name];
    SplitSummary {
        path: o["path"].as_str().unwrap_or_default().to_string(),
        documents: o["documents"].as_u64().unwrap_or(0),
        chars: o["chars"].as_u64().unwrap_or(0),
        bytes: o["bytes"].as_u64().unwrap_or(0),
    }
}

/// The testable core: everything `prepare_dataset` does except the job slot and the events.
pub(crate) fn do_prepare(
    p: &PrepareParams,
    stop: StopCondition,
    progress: &mut dyn FnMut(PrepareProgress),
) -> Result<PrepareResult, String> {
    let o = options(p, stop)?;
    let t0 = std::time::Instant::now();
    let r = prepare(&o, progress).map_err(gui_wording)?;
    let files = r.manifest["inputs"].as_array().map_or(0, Vec::len);
    Ok(PrepareResult {
        out_dir: o.out.clone(),
        manifest_path: r.manifest_path.to_string_lossy().into_owned(),
        files,
        train: split(&r.manifest, "train"),
        val: split(&r.manifest, "val"),
        test: split(&r.manifest, "test"),
        summary: r.summary(&o),
        rejected: r.rejected,
        lossy_repaired: r.lossy_repaired,
        seconds: t0.elapsed().as_secs_f64(),
    })
}

/// Clean, deduplicate and split text files into train/val/test with a manifest.
/// Progress streams as `prepare-progress` events; `cancel_job("prepare")` ends
/// the run between documents and leaves every previous output untouched.
#[tauri::command]
pub async fn prepare_dataset<R: Runtime>(
    app: AppHandle<R>,
    state: State<'_, AppState>,
    params: PrepareParams,
) -> Result<PrepareResult, CmdError> {
    let job = state.jobs.start(Job::Prepare)?;
    crate::infra::error::blocking(move || {
        let mut emit = |p: PrepareProgress| {
            let _ = app.emit(
                "prepare-progress",
                serde_json::json!({
                    "file": p.file, "files": p.files, "path": p.path,
                    "bytesDone": p.bytes_done, "bytesTotal": p.bytes_total, "documents": p.documents,
                }),
            );
        };
        do_prepare(&params, job.stop().clone(), &mut emit)
    })
    .await
}
