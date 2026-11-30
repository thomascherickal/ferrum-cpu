use super::{FinetuneRun, OLD_CHECKPOINT_NOTE};
use crate::llm_train::test_support::tiny;
use crate::llm_train::LlamaTrainer;
use crate::optim::{Adam, LrSchedule};
use crate::rng::Rng;

/// 40 tokens at seq 6 and batch 4: 35 windows, 9 steps an epoch (the last one short).
fn corpus() -> Vec<usize> {
    (0..40).map(|i| (i * 7 + i / 5) % 6).collect()
}

/// Dropout draws from the RNG every step and the warmup schedule depends on the run's
/// total, so both have to be resumed exactly for the bytes to match.
fn run() -> FinetuneRun {
    FinetuneRun {
        corpus_id: Some("sha256:aa".into()),
        batch: 4,
        seq: 6,
        lr: 0.02,
        warmup: 3,
        clip: 1.0,
        weight_decay: 0.01,
        dropout: 0.1,
    }
}

fn trainer(r: &FinetuneRun) -> LlamaTrainer {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    t.set_optimizer(Adam::new(r.lr));
    t.set_weight_decay(r.weight_decay);
    t.set_dropout(r.dropout);
    t.set_grad_clip((r.clip > 0.0).then_some(r.clip));
    t
}

/// What `finetune-gguf` and the GUI do: begin the run, span the schedule from the step it
/// returns, run `epochs` epochs, stopping after step `stop` (never the run's last).
fn drive(
    t: &mut LlamaTrainer,
    r: &FinetuneRun,
    epochs: u64,
    threads: usize,
    rng: &mut Rng,
    stop: u64,
) {
    let tokens = corpus();
    let base = t.begin_run(r, tokens.len()).unwrap();
    let total = base + 9 * epochs;
    if r.warmup > 0 {
        t.set_lr_schedule(Some(LrSchedule::warmup_cosine(r.lr, r.warmup, total)));
    }
    for _ in 0..epochs {
        let (_, halted) = t
            .finetune_epoch_until(&tokens, r.seq, r.batch, rng, threads, &mut |s| {
                s >= stop && s < total
            })
            .unwrap();
        if halted {
            break;
        }
    }
}

/// Run 3 epochs, or stop after `stop` steps, save, reload into a fresh trainer and run the
/// epochs not finished; return the final checkpoint.
fn interrupted(threads: usize, stop: u64) -> Vec<u8> {
    let r = run();
    let mut a = trainer(&r);
    let mut rng = Rng::new(5);
    drive(&mut a, &r, 3, threads, &mut rng, stop);
    assert_eq!(a.step_count(), stop);
    let bytes = a.save_checkpoint(&rng);
    let mut b = trainer(&r);
    let mut rng = b.load_checkpoint_into(&bytes).unwrap();
    drive(&mut b, &r, 3 - stop / 9, threads, &mut rng, u64::MAX);
    b.save_checkpoint(&rng)
}

fn resumed() -> LlamaTrainer {
    let r = run();
    let mut t = trainer(&r);
    let mut rng = Rng::new(5);
    drive(&mut t, &r, 1, 1, &mut rng, 4);
    let mut u = trainer(&r);
    u.load_checkpoint_into(&t.save_checkpoint(&rng)).unwrap();
    u
}

/// Written by Ferrum before the run keys existed: 3 of 9 steps of the first epoch of
/// `tiny(6, 8, 2, 2, 16, 1)`, lr 0.02, seq 6, batch 4, seed 5, on `(0..40).map(|i| i * 7 % 6)`.
const PRE_RUN_KEYS: &[u8] = include_bytes!("../../testdata/pre_epoch_rng.flck");

mod part_a;
mod part_b;
mod part_c;
mod part_d;
