//! The epoch/step training loop with resume, validation and checkpointing.
mod net;
mod plan;
mod progress;
mod resume;
mod run;
mod step;

pub(super) use self::net::prepare_net;
pub(super) use self::run::run_training;

use self::plan::plan;
use self::progress::write_checkpoint;
#[cfg(test)]
use self::progress::{progress_line, tokens_per_step};
#[cfg(test)]
use self::resume::reshuffle_note;
use self::resume::resume_point;
use self::step::StepCtx;
use crate::error::Result;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::metrics_log::CsvLog;
use crate::train_transformer::{steps_over, EpochStart, TokenSource, TransformerNet};

/// [`run_training`] with the `metrics_csv` log opened by `open_csv(path, append)`, so a test
/// can hand it a writer that fails.
fn run_training_with<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &mut S,
    cfg: &TransformerConfig,
    threads: usize,
    rng: &mut Rng,
    on_epoch: &mut dyn FnMut(&TransformerNet, usize, f32) -> Result<bool>,
    open_csv: impl FnOnce(&str, bool) -> Result<CsvLog>,
) -> Result<()> {
    let p = plan(net, tokens, cfg, threads)?;
    let (batch, steps_per_epoch, total_steps) = (p.batch, p.steps_per_epoch, p.total_steps);
    let adam = Adam::new(cfg.lr);
    cfg.stop.clear_record();
    let mut step = StepCtx::open(net, cfg, total_steps, p.step_tokens, open_csv)?;
    let (mut ep, mut partial, mut replay) =
        resume_point(net, tokens.len(), batch, steps_per_epoch)?;
    loop {
        let remaining = total_steps.saturating_sub(net.step_count());
        if (p.budgeted && remaining == 0) || (!p.budgeted && ep >= cfg.epochs) {
            break;
        }
        ep += 1;
        step.epoch = ep;
        let epoch_left = (steps_per_epoch - partial) as usize;
        partial = 0;
        let max_steps = if p.budgeted {
            (remaining as usize).min(epoch_left)
        } else {
            epoch_left
        };
        // Record where this epoch began, so a checkpoint written inside it can replay it.
        let (start, skip) = replay.take().unwrap_or((
            EpochStart {
                rng: rng.state(),
                step: net.step_count(),
                epoch: ep as u64,
            },
            0,
        ));
        net.epoch_start = Some(start);
        let replay_rng = (skip > 0).then(|| (Rng::from_state(start.rng), skip));
        let mut hook = |n: &TransformerNet, r: &Rng| step.on_step(n, r);
        let loss = steps_over(
            net, tokens, batch, &adam, rng, threads, max_steps, replay_rng, &mut hook,
        )?;
        vprintln!(
            "[slm::train] epoch {ep}: step {}/{total_steps}, loss={loss:.6}",
            net.step_count()
        );
        // After a stop the (partial) epoch is still reported, so a validated run
        // keeps its best-so-far model; then the final checkpoint below is written.
        if !on_epoch(net, ep, loss)? || step.halted {
            break;
        }
    }
    if !cfg.checkpoint_path.is_empty() {
        write_checkpoint(&cfg.checkpoint_path, net, rng)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
