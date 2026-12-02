//! The setup step of the training loop: batch, RAM gate, step budget, LR schedule.
use super::progress::tokens_per_step;
use crate::error::Result;
use crate::slm::config::TransformerConfig;
use crate::slm::memory::{available_memory_bytes, memory_gate};
use crate::train_transformer::{TokenSource, TransformerNet};

/// The run's shape, fixed before the first step.
pub(super) struct Plan {
    pub(super) batch: usize,
    /// Tokens one optimizer step consumes (`batch × context`).
    pub(super) step_tokens: usize,
    pub(super) steps_per_epoch: u64,
    /// `true` when `cfg.max_tokens` (not `cfg.epochs`) bounds the run.
    pub(super) budgeted: bool,
    pub(super) total_steps: u64,
}

/// Size the run, refuse it if it cannot fit in RAM, and install the cosine schedule if asked.
pub(super) fn plan<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &S,
    cfg: &TransformerConfig,
    threads: usize,
) -> Result<Plan> {
    let t = net.context_len();
    let batch = cfg.batch_size.max(1);
    // Refused whatever the RAM guard knows: where the free RAM is unknown (non-Linux) the guard
    // only enforces its hard cap, and an absurd batch would otherwise overflow the product below.
    let step_tokens = tokens_per_step(batch, t)?;
    let windows = tokens.len().saturating_sub(t + 1) / net.window_stride() + 1;
    memory_gate(
        cfg.skip_memory_check,
        net.train_peak_bytes(windows, batch, threads.max(1).min(batch)),
        available_memory_bytes(),
    )?;
    let steps_per_epoch = windows.div_ceil(batch).max(1) as u64;
    let budgeted = cfg.max_tokens > 0;
    let total_steps = if budgeted {
        cfg.max_tokens.div_ceil(step_tokens as u64)
    } else {
        cfg.epochs as u64 * steps_per_epoch
    };
    if cfg.cosine_lr {
        net.set_lr_schedule(Some(crate::optim::LrSchedule::warmup_cosine(
            cfg.lr,
            cfg.warmup_steps,
            total_steps,
        )));
    }
    Ok(Plan {
        batch,
        step_tokens,
        steps_per_epoch,
        budgeted,
        total_steps,
    })
}
