//! The epoch/step training loop with resume, validation and checkpointing.
use crate::error::{InferError, Result};
use crate::optim::Adam;
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::slm::memory::{available_memory_bytes, memory_gate};
use crate::slm::metrics_log::{format_eta, CsvLog, Row};
use crate::train_transformer::checkpoint::RunSettings;
use crate::train_transformer::{steps_over, EpochStart, TokenSource, TransformerNet};

/// A fresh (or checkpoint-resumed) training net configured from `cfg`.
pub(super) fn prepare_net(
    cfg: &TransformerConfig,
    vocab: usize,
    rng: &mut Rng,
) -> Result<TransformerNet> {
    let ckpt = std::path::Path::new(&cfg.checkpoint_path);
    let mut net = if cfg.resume && !cfg.checkpoint_path.is_empty() && ckpt.exists() {
        let (net, ckpt_rng) = TransformerNet::load_checkpoint_from_vec(std::fs::read(ckpt)?)?;
        if net.vocab_size() != vocab || net.context_len() != cfg.context_len {
            return Err(InferError::DimMismatch(format!(
                "checkpoint has vocab {} / context {}, this run needs vocab {vocab} / context {}",
                net.vocab_size(),
                net.context_len(),
                cfg.context_len
            )));
        }
        crate::resume::check_corpus(
            net.corpus_id.as_deref(),
            cfg.corpus_id.as_deref(),
            " (a text corpus and the token file made from it have different ids, so neither \
             resumes the other's checkpoint)",
        )?;
        if let Some(was) = &net.run_settings {
            if let Some(note) = was.compare(&RunSettings::of(cfg))? {
                crate::verbose::log_line(&note); // also reaches a GUI log sink
            }
        } else {
            crate::verbose::log_line(
                "note: the checkpoint predates its recorded training settings; batch, stride \
                 and learning-rate settings could not be compared",
            );
        }
        *rng = ckpt_rng;
        vprintln!(
            "[slm::train] resumed {} at step {}",
            ckpt.display(),
            net.step_count()
        );
        net
    } else {
        TransformerNet::new(
            vocab,
            cfg.context_len,
            cfg.embed_dim,
            cfg.num_heads,
            cfg.hidden_dim,
            cfg.num_blocks,
            rng,
        )?
    };
    // A run without an id keeps the checkpoint's; one with an id (re)records it.
    net.corpus_id = cfg.corpus_id.clone().or(net.corpus_id.take());
    net.run_settings = Some(RunSettings::of(cfg));
    net.set_qat(cfg.qat);
    net.set_weight_decay(cfg.weight_decay);
    net.set_dropout(cfg.dropout);
    net.set_weight_tying(cfg.weight_tying);
    net.set_grad_clip((cfg.grad_clip > 0.0).then_some(cfg.grad_clip));
    net.set_window_stride(if cfg.window_stride == 0 {
        cfg.context_len
    } else {
        cfg.window_stride
    });
    vprintln!(
        "[slm::train] {} params, lr={}, wd={}, dropout={}, qat={}, stride={}, tied={}",
        net.num_params(),
        cfg.lr,
        cfg.weight_decay,
        cfg.dropout,
        cfg.qat,
        net.window_stride(),
        cfg.weight_tying
    );
    Ok(net)
}

/// The throttled progress line printed every `log_every_steps` steps. The ETA assumes the
/// steps so far are typical of the remaining ones.
fn progress_line(
    step: u64,
    total_steps: u64,
    steps_done: u64,
    tokens_done: f64,
    secs: f64,
    grad_norm: Option<f32>,
) -> String {
    let rate = tokens_done / secs.max(1e-9);
    let eta = secs / steps_done.max(1) as f64 * total_steps.saturating_sub(step) as f64;
    let norm = grad_norm.map_or(String::new(), |n| format!("  grad_norm {n:.3}"));
    format!(
        "[train] step {step}/{total_steps}  tokens/s {rate:.0}{norm}  elapsed {secs:.0}s  eta {}",
        format_eta(eta)
    )
}

/// Where a resumed net picks up: the epochs already finished, the steps an older checkpoint
/// has done in the current epoch (it is reshuffled), and for a checkpoint written inside an
/// epoch, that epoch's start and the steps done in it (its window order is replayed).
type ResumePoint = (usize, u64, Option<(EpochStart, usize)>);

fn resume_point(
    net: &TransformerNet,
    n_tokens: usize,
    batch: usize,
    steps_per_epoch: u64,
) -> Result<ResumePoint> {
    let step = net.step_count();
    let Some(start) = net.epoch_start else {
        let partial = step % steps_per_epoch;
        if partial > 0 {
            crate::verbose::log_line(&reshuffle_note(step)); // also reaches a GUI log sink
        }
        return Ok(((step / steps_per_epoch) as usize, partial, None));
    };
    // The epoch's real length: with a stride above 1 it varies with the drawn grid phase.
    let order = net.epoch_window_starts(n_tokens, &mut Rng::from_state(start.rng))?;
    let done = (step - start.step) as usize;
    Ok(if done < order.len().div_ceil(batch) {
        (start.epoch as usize - 1, 0, Some((start, done)))
    } else {
        // Written on the epoch's last step: it is finished and the next one starts fresh.
        (start.epoch as usize, 0, None)
    })
}

/// What a resume from a checkpoint without `ferrum.ckpt.epoch_rng` (written before Ferrum
/// stored it) prints: the rest of its epoch runs in a fresh order, so the result is close
/// to, not bit-identical with, an uninterrupted run.
fn reshuffle_note(step: u64) -> String {
    format!(
        "note: the checkpoint (step {step}) predates ferrum.ckpt.epoch_rng; the rest of its \
         epoch is reshuffled, so the result will differ slightly from an uninterrupted run"
    )
}

/// Write a training checkpoint atomically (temp file + rename), so a crash
/// mid-write never leaves a truncated checkpoint behind.
fn write_checkpoint(path: &str, net: &TransformerNet, rng: &Rng) -> Result<()> {
    crate::fs_atomic::atomic_write(path, &net.save_checkpoint(rng))
}

/// The training loop shared by every config-driven trainer: runs `cfg.epochs`
/// epochs, or until `cfg.max_tokens` is spent, checkpointing as configured.
/// `on_epoch(net, epoch, mean_loss)` runs after each (possibly partial) epoch
/// and returns `false` to stop early.
pub(super) fn run_training<S: TokenSource>(
    net: &mut TransformerNet,
    tokens: &mut S,
    cfg: &TransformerConfig,
    threads: usize,
    rng: &mut Rng,
    on_epoch: &mut dyn FnMut(&TransformerNet, usize, f32) -> Result<bool>,
) -> Result<()> {
    run_training_with(net, tokens, cfg, threads, rng, on_epoch, CsvLog::open)
}

/// Tokens one optimizer step consumes (`batch` windows of `t` tokens), or an error when the
/// product does not fit a `usize`.
fn tokens_per_step(batch: usize, t: usize) -> Result<usize> {
    batch.checked_mul(t).ok_or_else(|| {
        InferError::DimMismatch(format!(
            "--batch {batch} x --context {t} is too large to train (the product overflows); \
             lower --batch or --context"
        ))
    })
}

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
