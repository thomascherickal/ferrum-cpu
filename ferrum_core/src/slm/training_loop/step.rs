//! The per-step hook of the training loop: metrics row, checkpoint, progress line, stop check.
use super::progress::{progress_line, write_checkpoint};
use crate::error::Result;
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::metrics_log::{CsvLog, Row};
use crate::train_transformer::TransformerNet;
use std::time::Instant;

/// The state the per-step hook reads and updates across one run.
pub(super) struct StepCtx<'a> {
    pub(super) cfg: &'a TransformerConfig,
    /// The open `metrics_csv` log, if one was asked for.
    pub(super) csv: Option<CsvLog>,
    pub(super) t0: Instant,
    /// The step count the run started (or resumed) at.
    pub(super) start_step: u64,
    pub(super) total_steps: u64,
    pub(super) tokens_per_step: f64,
    /// The 1-based epoch in progress, written by the epoch loop.
    pub(super) epoch: usize,
    /// Set when a stop request ended the run after a step.
    pub(super) halted: bool,
}

impl<'a> StepCtx<'a> {
    /// Start the clock, open the `metrics_csv` log and switch grad-norm tracking on if shown.
    pub(super) fn open(
        net: &mut TransformerNet,
        cfg: &'a TransformerConfig,
        total_steps: u64,
        step_tokens: usize,
        open_csv: impl FnOnce(&str, bool) -> Result<CsvLog>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let start_step = net.step_count();
        let csv = (!cfg.metrics_csv.is_empty())
            .then(|| open_csv(&cfg.metrics_csv, cfg.resume))
            .transpose()?;
        // The gradient norm costs a pass over the gradients: only measure it when it is shown.
        net.set_track_grad_norm(cfg.log_every_steps > 0 || csv.is_some());
        Ok(StepCtx {
            cfg,
            csv,
            t0,
            start_step,
            total_steps,
            tokens_per_step: step_tokens as f64,
            epoch: 0,
            halted: false,
        })
    }

    /// Run after every optimizer step; `Ok(false)` stops the run.
    pub(super) fn on_step(&mut self, n: &TransformerNet, r: &Rng) -> Result<bool> {
        let cfg = self.cfg;
        let m = n.last_step_metrics();
        if let (Some(log), Some(m)) = (self.csv.as_mut(), m) {
            let step = n.step_count();
            log.write(&Row {
                step,
                epoch: self.epoch,
                loss: m.loss,
                lr: n.lr_schedule().map_or(cfg.lr, |s| s.lr_at(step)),
                grad_norm: m.grad_norm,
                tokens: self.tokens_per_step,
                elapsed: self.t0.elapsed().as_secs_f64(),
            })?;
        }
        let (ckpt, every) = (&cfg.checkpoint_path, cfg.checkpoint_every);
        if !ckpt.is_empty() && every > 0 && n.step_count().is_multiple_of(every) {
            write_checkpoint(ckpt, n, r)?;
        }
        let log_every = cfg.log_every_steps;
        if log_every > 0 && n.step_count().is_multiple_of(log_every) {
            let done = (n.step_count() - self.start_step) as f64 * self.tokens_per_step;
            println!(
                "{}",
                progress_line(
                    n.step_count(),
                    self.total_steps,
                    n.step_count() - self.start_step,
                    done,
                    self.t0.elapsed().as_secs_f64(),
                    m.and_then(|m| m.grad_norm),
                )
            );
        }
        // A stop request ends the run after this step, unless it was the last one.
        if n.step_count() < self.total_steps {
            if let Some(cause) = cfg.stop.should_stop() {
                cfg.stop.note_stop(cause, n.step_count());
                self.halted = true;
                return Ok(false);
            }
        }
        Ok(true)
    }
}
