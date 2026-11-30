use super::*;

/// Architectures served through `LlamaModel` (what `Gguf::load_llama_prec` accepts).
pub(crate) const IMPORTED_ARCHS: &[&str] = &["llama", "qwen2"];

/// A model file, opened but not yet loaded (the model thread loads it).
pub(crate) enum ModelFile {
    /// Ferrum's own model (`gpt2`/`ferrum` layout): the whole file, loaded as before.
    Ferrum(Vec<u8>),
    /// An imported GGUF, header parsed (tensor data streamed on load), with the precision to
    /// load at and the file's SHA-256.
    Imported {
        gguf: Gguf,
        prec: Option<QKind>,
        sha256: String,
    },
}

/// SHA-256 of the file at `path`, read in 1 MiB chunks so a large file is never resident.
pub(super) fn sha256_file(path: &str) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let (mut h, mut buf) = (Sha256::new(), vec![0u8; 1 << 20]);
    loop {
        match f.read(&mut buf)? {
            0 => break,
            n => h.update(&buf[..n]),
        }
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Open `path`. Ferrum's own layouts (and anything that is not a readable GGUF, which then
/// fails with the old error) read the whole file; `llama`/`qwen2` are checked for a tokenizer
/// and against the RAM guard (`avail` bytes free, `None` = unknown, never refuses; `force`
/// skips it) at precision `prec`; any other architecture is refused by name.
pub(crate) fn open(
    path: &str,
    prec: Option<QKind>,
    force: bool,
    avail: Option<usize>,
) -> Result<ModelFile, String> {
    let arch = Gguf::open(path)
        .ok()
        .and_then(|g| Some((g.architecture()?.to_string(), g)));
    let gguf = match arch {
        Some((a, g)) if IMPORTED_ARCHS.contains(&a.as_str()) => g,
        Some((a, _)) if a != "gpt2" && a != "ferrum" => {
            return Err(format!(
                "cannot serve {path}: architecture '{a}' is not supported (Ferrum's own gpt2 / \
                 ferrum models, or imported {} GGUFs)",
                IMPORTED_ARCHS.join(" / ")
            ))
        }
        _ => {
            return std::fs::read(path)
                .map(ModelFile::Ferrum)
                .map_err(|e| format!("cannot read {path}: {e}"))
        }
    };
    if GgufTokenizer::from_gguf(&gguf).is_err() {
        return Err(format!(
            "cannot serve {path}: the GGUF has no tokenizer, and the server reads text"
        ));
    }
    if let Some(e) = avail.and_then(|avail| {
        memory_error(
            "resident memory",
            resident_bytes(&gguf, prec),
            avail,
            force,
            "try a smaller --quant, or pass --force to attempt it anyway.",
        )
    }) {
        return Err(e);
    }
    let sha256 = crate::fmt_err(sha256_file(path), &format!("cannot read {path}"))?;
    Ok(ModelFile::Imported { gguf, prec, sha256 })
}

/// Load `file` into a backend (on the model thread: `GenerativeSLM` is not `Send`).
pub(crate) fn load(file: ModelFile) -> Result<(Backend, Info), String> {
    match file {
        ModelFile::Ferrum(bytes) => {
            let m = crate::str_err(GenerativeSLM::from_bytes(&bytes))?;
            let info = info_for(&m, &bytes);
            Ok((Backend::Ferrum(m), info))
        }
        ModelFile::Imported { gguf, prec, sha256 } => {
            let tok = crate::str_err(GgufTokenizer::from_gguf(&gguf))?;
            let model = crate::str_err(gguf.load_llama_prec(prec))?;
            let info = info_for_imported(&gguf, &model, &tok, prec, sha256);
            Ok((Backend::Imported(Imported::new(model, tok, &gguf)), info))
        }
    }
}
