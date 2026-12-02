//! The epoch/step training loop with resume, validation and checkpointing.
mod net;
mod progress;
mod resume;
mod run;

pub(super) use self::net::prepare_net;
pub(super) use self::run::run_training;

use self::progress::{progress_line, tokens_per_step, write_checkpoint};
#[cfg(test)]
use self::resume::reshuffle_note;
use self::resume::resume_point;
use crate::error::Result;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::memory::{available_memory_bytes, memory_gate};
use crate::slm::metrics_log::{CsvLog, Row};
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
    let adam = Adam::new(cfg.lr);
    cfg.stop.clear_record();
    let ckpt = &cfg.checkpoint_path;
    let every = cfg.checkpoint_every;
    let t0 = std::time::Instant::now();
    let start_step = net.step_count();
    let log_every = cfg.log_every_steps;
    let tokens_per_step = step_tokens as f64;
    let halted = std::cell::Cell::new(false);
    let epoch = std::cell::Cell::new(0usize);
    let mut csv = (!cfg.metrics_csv.is_empty())
        .then(|| open_csv(&cfg.metrics_csv, cfg.resume))
        .transpose()?;
    // The gradient norm costs a pass over the gradients: only measure it when it is shown.
    net.set_track_grad_norm(log_every > 0 || csv.is_some());
    let mut on_step = |n: &TransformerNet, r: &Rng| -> Result<bool> {
        let m = n.last_step_metrics();
        if let (Some(log), Some(m)) = (csv.as_mut(), m) {
            let step = n.step_count();
            log.write(&Row {
                step,
                epoch: epoch.get(),
                loss: m.loss,
                lr: n.lr_schedule().map_or(cfg.lr, |s| s.lr_at(step)),
                grad_norm: m.grad_norm,
                tokens: tokens_per_step,
                elapsed: t0.elapsed().as_secs_f64(),
            })?;
        }
        if !ckpt.is_empty() && every > 0 && n.step_count().is_multiple_of(every) {
            write_checkpoint(ckpt, n, r)?;
        }
        if log_every > 0 && n.step_count().is_multiple_of(log_every) {
            let done = (n.step_count() - start_step) as f64 * tokens_per_step;
            println!(
                "{}",
                progress_line(
                    n.step_count(),
                    total_steps,
                    n.step_count() - start_step,
                    done,
                    t0.elapsed().as_secs_f64(),
                    m.and_then(|m| m.grad_norm),
                )
            );
        }
        // A stop request ends the run after this step, unless it was the last one.
        if n.step_count() < total_steps {
            if let Some(cause) = cfg.stop.should_stop() {
                cfg.stop.note_stop(cause, n.step_count());
                halted.set(true);
                return Ok(false);
            }
        }
        Ok(true)
    };
    let (mut ep, mut partial, mut replay) =
        resume_point(net, tokens.len(), batch, steps_per_epoch)?;
    loop {
        let remaining = total_steps.saturating_sub(net.step_count());
        if (budgeted && remaining == 0) || (!budgeted && ep >= cfg.epochs) {
            break;
        }
        ep += 1;
        epoch.set(ep);
        let epoch_left = (steps_per_epoch - partial) as usize;
        partial = 0;
        let max_steps = if budgeted {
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
        let loss = steps_over(
            net,
            tokens,
            batch,
            &adam,
            rng,
            threads,
            max_steps,
            (skip > 0).then(|| (Rng::from_state(start.rng), skip)),
            &mut on_step,
        )?;
        vprintln!(
            "[slm::train] epoch {ep}: step {}/{total_steps}, loss={loss:.6}",
            net.step_count()
        );
        // After a stop the (partial) epoch is still reported, so a validated run
        // keeps its best-so-far model; then the final checkpoint below is written.
        if !on_epoch(net, ep, loss)? || halted.get() {
            break;
        }
    }
    if !ckpt.is_empty() {
        write_checkpoint(ckpt, net, rng)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
