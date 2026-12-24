use super::*;
use crate::preset::Preset;
use ferrum_core::{CheckpointInfo, TransformerConfig};

/// The checked run configuration: the preset, the config (with a resumed checkpoint's
/// architecture applied) and that checkpoint's header.
type Checked = (
    Option<&'static Preset>,
    TransformerConfig,
    Option<CheckpointInfo>,
);

/// Every check `train` makes before it spends time training, and the config it trains with.
pub(super) fn checked_config(
    args: &Args,
    corpus_path: &str,
    model_path: &str,
) -> Result<Checked, Box<dyn std::error::Error>> {
    if let Some(tok) = reused_tokenizer_with_val(args) {
        println!(
            "note: reusing {tok}; if it was trained without --val it has seen the validation text"
        );
    }
    if let (Some(res), Some(ck)) = (
        args.value("resume")
            .map(str::trim)
            .filter(|s| !s.is_empty()),
        args.value("checkpoint")
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        if res != ck {
            return Err(format!(
                "cannot pass both --resume ({res}) and --checkpoint ({ck}) with different paths"
            )
            .into());
        }
    }
    let preset = crate::preset::selected(args)?;
    let mut cfg = args.config();
    // Only a run that writes a checkpoint needs the corpus identity.
    if !cfg.checkpoint_path.is_empty() {
        cfg.corpus_id = Some(crate::util::fmt_err(
            slm_cli::hash::file_id(corpus_path),
            &format!("cannot read corpus {corpus_path}"),
        )?);
    }
    cfg.stop = crate::stop::condition(args, model_path)?;
    check_lr(cfg.lr)?;
    check_regularizers(cfg.dropout, cfg.weight_decay, cfg.grad_clip)?;
    let budget = args.get("tokens", 0.0f64);
    check_token_budget(budget)?;
    if budget == 0.0 {
        check_epochs(cfg.epochs, true)?; // with a budget the epoch count is ignored
    }
    check_batch_threads(cfg.batch_size, args.get("threads", 0))?;
    // No two files may be one file, and every output must be writable before hours of training.
    let ck_label = if cfg.resume {
        "--resume"
    } else {
        "--checkpoint"
    };
    check_distinct_paths(&[
        ("the model output", model_path),
        (ck_label, &cfg.checkpoint_path),
        ("--tokenizer", &cfg.tokenizer_path),
        ("the corpus", corpus_path),
        ("--metrics-csv", &cfg.metrics_csv),
    ])?;
    check_writable(model_path)?;
    if !cfg.checkpoint_path.is_empty() {
        check_writable(&cfg.checkpoint_path)?;
    }
    if !cfg.metrics_csv.is_empty() {
        check_writable(&cfg.metrics_csv)?;
    }
    if cfg.vocab_size > 0
        && !cfg.tokenizer_path.is_empty()
        && !std::path::Path::new(&cfg.tokenizer_path).exists()
    {
        check_writable(&cfg.tokenizer_path)?;
    }
    let resumed = cfg
        .resume
        .then(|| crate::resume::read_info(&cfg.checkpoint_path))
        .flatten();
    if let Some(info) = &resumed {
        crate::resume::apply(args, &mut cfg, info);
    }
    Ok((preset, cfg, resumed))
}
