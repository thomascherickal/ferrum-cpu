use super::*;

/// The kinds `info` tells apart.
#[derive(Debug, PartialEq)]
pub enum FileKind {
    /// A Ferrum model (`gpt2`, `ferrum`, no architecture) or a file that is not a
    /// readable GGUF: the model loader describes it or reports the precise error.
    Model,
    /// An imported model of this architecture (llama, qwen2, or one Ferrum cannot run).
    Imported(String),
    /// A file Ferrum writes that is not a model.
    Other(OtherFile),
}

/// A non-model Ferrum file: its `general.architecture`, a one-line description,
/// and the fields `info` prints, in order.
#[derive(Debug, PartialEq)]
pub struct OtherFile {
    pub architecture: &'static str,
    pub version: u32,
    pub kind: String,
    pub fields: Vec<(&'static str, String)>,
}

/// Detect the kind of the file at `path`. Only the non-model kinds are read further
/// (a checkpoint's header, a token file's header, a tokenizer file in full); an error
/// there is returned as text.
pub fn detect(path: &str) -> Result<FileKind, String> {
    let Ok(g) = Gguf::open(path) else {
        return Ok(FileKind::Model);
    };
    let other = |architecture, kind: String, fields| {
        Ok(FileKind::Other(OtherFile {
            architecture,
            version: g.version,
            kind,
            fields,
        }))
    };
    let read = || crate::util::fmt_err(std::fs::read(path), &format!("cannot read {path}"));
    match g.architecture() {
        Some("gpt2" | "ferrum") | None => Ok(FileKind::Model),
        Some("ferrum-checkpoint") => {
            let c = crate::util::err_str(TransformerNet::checkpoint_info(read()?))?;
            other(
                "ferrum-checkpoint",
                "training checkpoint; continue it with train --resume".into(),
                vec![
                    ("Vocab", c.vocab.to_string()),
                    ("Context", c.context.to_string()),
                    ("Embed", c.embed.to_string()),
                    ("Heads", c.heads.to_string()),
                    ("Hidden", c.hidden.to_string()),
                    ("Blocks", c.blocks.to_string()),
                    ("Step", c.step.to_string()),
                ],
            )
        }
        Some("ferrum-tokens") => {
            let f = crate::util::err_str(TokenFile::open(path))?;
            other(
                "ferrum-tokens",
                format!("pre-tokenized corpus; train on it with train {path} ..."),
                vec![
                    ("Tokens", f.len().to_string()),
                    ("Documents", f.documents().to_string()),
                    ("Vocab", f.vocab_size().to_string()),
                    (
                        "EOS id",
                        f.eos_id().map_or("none".into(), |e| e.to_string()),
                    ),
                    ("Tokenizer", format!("sha256 {}", f.tokenizer_sha256())),
                ],
            )
        }
        Some("ferrum-tokenizer") => {
            let t = crate::util::err_str(ByteBpeTokenizer::from_gguf_bytes(&read()?))?;
            let merges = g
                .meta("tokenizer.ggml.merges")
                .and_then(|m| m.array_len())
                .unwrap_or(0);
            other(
                "ferrum-tokenizer",
                "BPE tokenizer file; reuse it with train --tokenizer".into(),
                vec![
                    ("Vocab", t.vocab_size().to_string()),
                    ("Merges", merges.to_string()),
                ],
            )
        }
        Some("ferrum-llama-checkpoint") => other(
            "ferrum-llama-checkpoint",
            "fine-tune checkpoint; apply it with run-gguf --resume".into(),
            vec![],
        ),
        Some(arch) => Ok(FileKind::Imported(arch.to_string())),
    }
}
