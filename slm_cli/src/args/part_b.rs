use super::*;

pub(crate) const FINETUNE_FLAGS: Spec = &[
    ("epochs", Kind::Usize),
    ("lr", Kind::F32),
    ("batch", Kind::Usize),
    ("seq", Kind::Usize),
    ("weight_decay", Kind::F32),
    ("dropout", Kind::F32),
    ("clip", Kind::F32),
    ("warmup", Kind::U64),
    ("qat", Kind::Bool),
    ("seed", Kind::U64),
    ("threads", Kind::Usize),
    ("resume", Kind::Str),
    ("sample", Kind::Bool),
    ("temp", Kind::F32),
    ("max", Kind::Usize),
    ("force", Kind::Bool),
    ("max-seconds", Kind::F64),
];

pub(crate) const EXPORT_FLAGS: Spec = &[
    ("quant", Kind::Str),
    ("resume", Kind::Str),
    ("force", Kind::Bool),
];

pub(crate) const EXPORT_OLLAMA_FLAGS: Spec = &[("bin", Kind::Str), ("modelfile-only", Kind::Str)];

pub(crate) const EXPORT_LMSTUDIO_FLAGS: Spec = &[("repo", Kind::Str), ("bin", Kind::Str)];

pub(crate) const PREPARE_FLAGS: Spec = &[
    ("input", Kind::StrList),
    ("out", Kind::Str),
    ("doc-sep", Kind::Str),
    ("lossy", Kind::Bool),
    ("nfkc", Kind::Bool),
    ("lowercase", Kind::Bool),
    ("strip-gutenberg", Kind::Bool),
    ("min-chars", Kind::Usize),
    ("max-chars", Kind::Usize),
    ("dedup", Kind::Bool),
    ("val-frac", Kind::F64),
    ("test-frac", Kind::F64),
    ("seed", Kind::U64),
];

pub(crate) const TOKENIZE_FLAGS: Spec = &[
    ("tokenizer", Kind::Str),
    ("out", Kind::Str),
    ("doc-sep", Kind::Str),
];

pub(crate) const EVAL_FLAGS: Spec = &[("json", Kind::Str)];

pub(crate) const EVAL_GGUF_FLAGS: Spec = &[
    ("ctx", Kind::Usize),
    ("quant", Kind::Str),
    ("json", Kind::Str),
    ("resume", Kind::Str),
    ("force", Kind::Bool),
];

pub(crate) const NO_FLAGS: Spec = &[];

/// `run` takes the union of train and generate flags.
pub(crate) fn run_flags() -> Vec<(&'static str, Kind)> {
    TRAIN_FLAGS.iter().chain(GENERATE_FLAGS).copied().collect()
}

pub(crate) fn spec_for(cmd: &str) -> Option<Spec> {
    static RUN: std::sync::OnceLock<Vec<(&'static str, Kind)>> = std::sync::OnceLock::new();
    Some(match cmd {
        "train" => TRAIN_FLAGS,
        "run" => RUN.get_or_init(run_flags).as_slice(),
        "generate" | "gen" => GENERATE_FLAGS,
        "run-gguf" | "gguf" => RUN_GGUF_FLAGS,
        "finetune-gguf" | "finetune" => FINETUNE_FLAGS,
        "export-gguf" | "export" => EXPORT_FLAGS,
        "export-ollama" => EXPORT_OLLAMA_FLAGS,
        "export-lmstudio" => EXPORT_LMSTUDIO_FLAGS,
        "prepare" => PREPARE_FLAGS,
        "tokenize" => TOKENIZE_FLAGS,
        "eval" => EVAL_FLAGS,
        "eval-gguf" => EVAL_GGUF_FLAGS,
        "info" => NO_FLAGS,
        _ => return None,
    })
}
