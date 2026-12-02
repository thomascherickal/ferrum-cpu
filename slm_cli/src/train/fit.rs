use super::*;
use ferrum_core::{TransformerConfig, ValidationProgress};

/// Early stopping as tracked from the per-epoch callback, read after training.
pub(super) struct EarlyStop {
    pub(super) last_epoch: usize,
    pub(super) best_epoch: usize,
    pub(super) stale: usize,
    pub(super) patience: usize,
}

/// Train on `input` with progress lines (every epoch step, or every 5 s on a token budget).
pub(super) fn fit(
    input: Input,
    cfg: &TransformerConfig,
    args: &Args,
    threads: usize,
    rng: &mut Rng,
) -> Result<(GenerativeSLM, EarlyStop), Box<dyn std::error::Error>> {
    let epochs = cfg.epochs;
    let budgeted = cfg.max_tokens > 0;
    let report_every = (epochs / 20).max(1);
    // Budgeted runs have no known epoch count: report at most every 5 s.
    let last_report: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
    let report = |ep: usize, line: String| {
        let due = if budgeted {
            last_report.get().is_none_or(|t| t.elapsed().as_secs() >= 5)
        } else {
            ep == 1 || ep.is_multiple_of(report_every) || ep == epochs
        };
        if due {
            last_report.set(Some(Instant::now()));
            println!("{line}");
        }
    };
    let total = if budgeted {
        String::new()
    } else {
        format!("/{epochs}")
    };

    // Early stopping, tracked from the per-epoch callback: (last epoch, best epoch, epochs since best).
    let (mut last_epoch, mut best_epoch, mut stale) = (0, 0, 0);
    let patience: usize = args.get("patience", 0);
    let mut on_epoch =
        |ep: usize, loss: f32| report(ep, format!("  epoch {ep:>5}{total}   loss = {loss:.6}"));
    let mut on_val = |p: &ValidationProgress| {
        (last_epoch, stale) = (p.epoch, if p.is_best { 0 } else { stale + 1 });
        if p.is_best {
            best_epoch = p.epoch;
        }
        let best = if p.is_best { "  *best" } else { "" };
        report(
            p.epoch,
            format!(
                "  epoch {:>5}{total}   loss = {:.6}   val ppl = {:.3}{best}",
                p.epoch, p.train_loss, p.val.perplexity
            ),
        );
    };
    let val = args.value("val").map(|_| ValidationConfig {
        val_fraction: args.get("val", 0.1),
        patience,
    });
    let slm = dispatch(input, val, cfg, threads, rng, &mut on_epoch, &mut on_val)?;
    let early = EarlyStop {
        last_epoch,
        best_epoch,
        stale,
        patience,
    };
    Ok((slm, early))
}
