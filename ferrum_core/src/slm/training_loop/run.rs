//! The public entry of the training loop.
use super::run_training_with;
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::metrics_log::CsvLog;
use crate::train_transformer::{TokenSource, TransformerNet};

/// The training loop shared by every config-driven trainer: runs `cfg.epochs`
/// epochs, or until `cfg.max_tokens` is spent, checkpointing as configured.
/// `on_epoch(net, epoch, mean_loss)` runs after each (possibly partial) epoch
/// and returns `false` to stop early.
pub(in crate::slm) fn run_training<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &mut S,
    cfg: &TransformerConfig,
    threads: usize,
    rng: &mut Rng,
    on_epoch: &mut dyn FnMut(&TransformerNet, usize, f32) -> Result<bool>,
) -> Result<()> {
    run_training_with(net, tokens, cfg, threads, rng, on_epoch, CsvLog::open)
}
