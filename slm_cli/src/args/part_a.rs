/// How a `--flag` is parsed. Values are validated at parse time, so a typo
/// like `--context 12x` is an error instead of a silent default.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Bool,
    Usize,
    U64,
    F32,
    /// f64, so budgets like `5e7` parse.
    F64,
    Str,
    /// Repeatable string flag (`--stop a --stop b`).
    StrList,
}

/// A subcommand's accepted flags.
pub(crate) type Spec = &'static [(&'static str, Kind)];

pub(crate) const TRAIN_FLAGS: Spec = &[
    ("context", Kind::Usize),
    ("embed", Kind::Usize),
    ("heads", Kind::Usize),
    ("blocks", Kind::Usize),
    ("hidden", Kind::Usize),
    ("epochs", Kind::Usize),
    ("lr", Kind::F32),
    ("batch", Kind::Usize),
    ("vocab", Kind::Usize),
    ("seed", Kind::U64),
    ("threads", Kind::Usize),
    ("weight_decay", Kind::F32),
    ("dropout", Kind::F32),
    ("stride", Kind::Usize),
    ("tokens", Kind::F64),
    ("cosine", Kind::Bool),
    ("warmup", Kind::U64),
    ("clip", Kind::F32),
    ("tie", Kind::Bool),
    ("no-qat", Kind::Bool),
    ("quant", Kind::Str),
    ("debug", Kind::Bool),
    ("tokenizer", Kind::Str),
    ("checkpoint", Kind::Str),
    ("checkpoint-every", Kind::U64),
    ("resume", Kind::Str),
    ("val", Kind::F32),
    ("patience", Kind::Usize),
    ("force", Kind::Bool),
    ("sample", Kind::Bool),
    ("max-seconds", Kind::F64),
    ("preset", Kind::Str),
    ("metrics-csv", Kind::Str),
];

pub(crate) const GENERATE_FLAGS: Spec = &[
    ("chars", Kind::Usize),
    ("temp", Kind::F32),
    ("gen-seed", Kind::U64),
    ("stream", Kind::Bool),
    ("top-k", Kind::Usize),
    ("top-p", Kind::F32),
    ("repetition-penalty", Kind::F32),
    ("max-tokens", Kind::Usize),
    ("stop", Kind::StrList),
];

pub(crate) const RUN_GGUF_FLAGS: Spec = &[
    ("quant", Kind::Str),
    ("max", Kind::Usize),
    ("temp", Kind::F32),
    ("gen-seed", Kind::U64),
    ("top-k", Kind::Usize),
    ("top-p", Kind::F32),
    ("rep", Kind::F32),
    ("stop", Kind::StrList),
    ("ids", Kind::Str),
    ("raw", Kind::Bool),
    ("force", Kind::Bool),
    ("resume", Kind::Str),
];
