use super::flags::Hyper;
use super::*;
use ferrum_core::{Adam, FinetuneRun, LlamaModel, LlamaTrainer, LrSchedule, Rng};

/// Build + configure the trainer, resume its optimizer state if asked, and cap the threads.
/// Returns the trainer, its RNG, the step this run's first epoch begins at, and the threads.
pub(super) fn trainer(
    model: LlamaModel,
    hp: &Hyper,
    args: &Args,
    est: usize,
    n_tokens: usize,
    corpus_id: String,
) -> Result<(LlamaTrainer, Rng, u64, usize), Box<dyn std::error::Error>> {
    let mut tr = crate::util::fmt_err(LlamaTrainer::new(model), "cannot build trainer")?;
    tr.set_optimizer(Adam::new(hp.lr));
    tr.set_weight_decay(hp.weight_decay);
    tr.set_dropout(hp.dropout);
    tr.set_grad_clip(if hp.clip > 0.0 { Some(hp.clip) } else { None });
    tr.set_qat(hp.qat);

    // 5. Resume optimizer state if requested (continues where a prior run stopped).
    let resume = args
        .value("resume")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let rng = if let Some(ckpt) = resume {
        let bytes = crate::util::fmt_err(
            std::fs::read(ckpt),
            &format!("cannot read checkpoint {ckpt}"),
        )?;
        let r = crate::util::fmt_err(
            tr.load_checkpoint_from_vec(bytes),
            &format!("cannot resume from {ckpt}"),
        )?;
        println!("  resumed from {ckpt} at step {}", tr.step_count());
        r
    } else {
        Rng::new(hp.seed)
    };
    // Refuses a resume on another corpus, batch or --seq; notes changed lr settings. The
    // returned step is where this run's first epoch began (an interrupted epoch is replayed).
    let run = FinetuneRun {
        corpus_id: Some(corpus_id),
        batch: hp.batch,
        seq: hp.seq,
        lr: hp.lr,
        warmup: hp.warmup,
        clip: hp.clip,
        weight_decay: hp.weight_decay,
        dropout: hp.dropout,
    };
    let base = tr.begin_run(&run, n_tokens)?;

    // The schedule spans the *cumulative* step timeline (after any resume), so a
    // resumed run does not start past total_steps — which would pin the LR at 0.
    if hp.warmup > 0 {
        let total = base + hp.steps_per_epoch * hp.epochs as u64;
        tr.set_lr_schedule(Some(LrSchedule::warmup_cosine(
            hp.lr,
            hp.warmup,
            total.max(hp.warmup + 1),
        )));
    }

    let capped = finetune_threads(est, available_memory_bytes(), hp.threads);
    if let Some(note) = thread_cap_note(capped, hp.threads) {
        println!("{note}");
    }
    Ok((tr, rng, base, capped))
}
