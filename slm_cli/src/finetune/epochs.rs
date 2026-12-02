use super::flags::Hyper;
use super::*;
use ferrum_core::{LlamaTrainer, Rng, StopCause, StopCondition};

/// Print the run line, then train epoch by epoch. A stop request ends the run after a step
/// (never the last one); returns the cause and the step it stopped at.
pub(super) fn train_epochs(
    tr: &mut LlamaTrainer,
    rng: &mut Rng,
    tokens: &[usize],
    hp: &Hyper,
    base: u64,
    threads: usize,
    stop: &StopCondition,
) -> Result<Option<(StopCause, u64)>, Box<dyn std::error::Error>> {
    let Hyper {
        epochs,
        lr,
        batch,
        seq,
        weight_decay,
        dropout,
        clip,
        warmup,
        qat,
        num_windows,
        steps_per_epoch,
        ..
    } = *hp;
    println!(
        "\nFine-tuning: {epochs} epochs · seq {seq} · batch {batch} · lr {lr} · \
         wd {weight_decay} · dropout {dropout} · clip {clip} · {}{} · {threads} threads",
        if warmup > 0 {
            format!("warmup {warmup} ")
        } else {
            String::new()
        },
        if qat { "QAT int8" } else { "f32" },
    );
    println!("  {num_windows} windows · {steps_per_epoch} steps/epoch");

    // 6. Train. A stop request ends the run after a step (never the last one);
    // the checkpoint below is still written, so the run resumes.
    let total_steps = base + steps_per_epoch * epochs as u64;
    let mut stopped = None;
    for e in 0..epochs {
        let te = Instant::now();
        let (loss, halted) =
            tr.finetune_epoch_until(tokens, seq, batch, rng, threads, &mut |step| {
                let cause = if step < total_steps {
                    stop.should_stop()
                } else {
                    None
                };
                if cause.is_some() {
                    stopped = cause.map(|c| (c, step));
                }
                cause.is_some()
            })?;
        let secs = te.elapsed().as_secs_f32();
        let toks = (num_windows * seq) as f32;
        println!(
            "  epoch {:>3}/{epochs}  loss {loss:.4}  ppl {:.2}  [{:.1}s, {:.0} tok/s, lr {:.2e}]",
            e + 1,
            loss.exp(),
            secs,
            toks / secs.max(1e-6),
            tr.lr_schedule()
                .map(|s| s.lr_at(tr.step_count()))
                .unwrap_or(lr),
        );
        if halted {
            break;
        }
    }
    Ok(stopped)
}
