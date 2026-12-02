use super::*;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub path: String,
    pub bytes: u64,
    pub format: String,
    pub name: String,
    pub task: String,
    pub input_dim: usize,
    pub output_dim: usize,
    pub tokenizer: String,
    pub merges: usize,
    pub layers: usize,
    /// `"model"`, or what a non-model Ferrum file is (checkpoint, token file, tokenizer
    /// file); then the model fields are empty and `details` holds what `info` prints.
    pub kind: String,
    pub details: Vec<(String, String)>,
}

/// Inspect a saved model file, or describe a checkpoint, token file or tokenizer file
/// (the CLI's `info` detection, `slm_cli::file_kind`).
#[tauri::command]
pub fn model_info(path: String) -> Result<ModelInfo, CmdError> {
    checked_path("model path", &path, true)?;
    match slm_cli::file_kind::detect(&path)? {
        FileKind::Model => {}
        FileKind::Imported(arch) => {
            return Err(format!(
                "{path} is an imported '{arch}' GGUF, not a Ferrum model: inspect and run it in the GGUF tab"
            )
            .into())
        }
        FileKind::Other(o) => {
            let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
            return Ok(ModelInfo {
                path,
                bytes,
                format: format!("GGUF v{} ({})", o.version, o.architecture),
                name: String::new(),
                task: String::new(),
                input_dim: 0,
                output_dim: 0,
                tokenizer: String::new(),
                merges: 0,
                layers: 0,
                kind: o.kind,
                details: o
                    .fields
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
            });
        }
    }
    let raw = crate::infra::fmt_err(std::fs::read(&path), &format!("cannot read {path}"))?;
    let slm = crate::infra::fmt_err(GenerativeSLM::from_bytes(&raw), "not a valid model")?;
    let m = &slm.meta;
    let (tokenizer, merges) = if m.tokenizer_state.is_empty() {
        (
            format!("character-level ({} chars)", m.class_names.len()),
            0,
        )
    } else {
        let merges = m
            .tokenizer_state
            .split(';')
            .filter(|s| !s.is_empty())
            .count();
        (format!("byte-level BPE ({} tokens)", m.output_dim), merges)
    };
    Ok(ModelInfo {
        path: path.clone(),
        bytes: raw.len() as u64,
        format: crate::infra::fmt_err(ferrum_core::loader::gguf_format(&raw), "not a valid model")?,
        name: m.dataset_name.clone(),
        task: format!("{:?}", m.task),
        input_dim: m.input_dim,
        output_dim: m.output_dim,
        tokenizer,
        merges,
        layers: slm.model.len(),
        kind: "model".into(),
        details: Vec::new(),
    })
}
