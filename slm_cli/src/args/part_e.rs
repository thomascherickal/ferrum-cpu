use super::*;

impl Args {
    pub(crate) fn config(&self) -> TransformerConfig {
        let d = match crate::preset::selected(self) {
            Ok(Some(p)) => p.defaults(TransformerConfig::default()),
            _ => TransformerConfig::default(), // an unknown name is reported by `train_and_save`
        };
        TransformerConfig {
            context_len: self.get("context", d.context_len),
            embed_dim: self.get("embed", d.embed_dim),
            num_heads: self.get("heads", d.num_heads),
            num_blocks: self.get("blocks", d.num_blocks),
            hidden_dim: self.get("hidden", d.hidden_dim),
            epochs: self.get("epochs", d.epochs),
            lr: self.get("lr", d.lr),
            batch_size: self.get("batch", d.batch_size),
            vocab_size: self.get("vocab", d.vocab_size),
            weight_decay: self.get("weight_decay", d.weight_decay),
            dropout: self.get("dropout", d.dropout),
            window_stride: self.get("stride", d.window_stride),
            // f64 so budgets like `5e7` parse.
            max_tokens: self.get("tokens", 0.0f64) as u64,
            qat: !self.has("no-qat"),
            grad_clip: self.get("clip", d.grad_clip),
            cosine_lr: self.has("cosine"),
            warmup_steps: self.get("warmup", d.warmup_steps),
            weight_tying: self.has("tie"),
            tokenizer_path: self.get("tokenizer", d.tokenizer_path),
            // `--resume ckpt` resumes from and keeps writing to that file.
            checkpoint_path: self
                .value("resume")
                .or_else(|| self.value("checkpoint"))
                .map(String::from)
                .unwrap_or_default(),
            checkpoint_every: self.get("checkpoint-every", d.checkpoint_every),
            resume: self.value("resume").is_some(),
            metrics_csv: self.get("metrics-csv", String::new()),
            // `-v` prints a progress line every 10 optimizer steps.
            log_every_steps: if self.verbose { 10 } else { 0 },
            stop: d.stop,
            skip_memory_check: d.skip_memory_check,
            corpus_id: None,
        }
    }
}

/// The `--tokenizer` path when `--val` is set and that file already exists: a
/// reused tokenizer may have been trained on the held-out text too.
pub(crate) fn reused_tokenizer_with_val(args: &Args) -> Option<&str> {
    args.value("val")?;
    args.value("tokenizer")
        .filter(|p| std::path::Path::new(p).exists())
}

/// Whether to turn on the engine's internal logs. `train` and `run` use `-v`
/// for periodic progress lines instead and need `--debug` for the internals.
pub(crate) fn engine_debug(cmd: &str, args: &Args) -> bool {
    args.has("debug") || (args.verbose && !matches!(cmd, "train" | "run"))
}

pub(crate) fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Usize | Kind::U64 => "a non-negative integer",
        Kind::F32 | Kind::F64 => "a number",
        _ => "a string",
    }
}
