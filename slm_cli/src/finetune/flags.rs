use super::*;

/// The usage line and every flag check, before the model is opened.
pub(super) fn check_flags(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    if args.positional.len() < 3 {
        return Err(
            "usage: train_transformer finetune-gguf <model.gguf> <corpus.txt> <out.flck> \
                    [--epochs N] [--lr F] [--batch N] [--seq N] [--warmup N] [--clip F] \
                    [--weight_decay F] [--dropout F] [--threads N] [--qat] [--seed N] \
                    [--resume ckpt.flck] [--sample]"
                .into(),
        );
    }
    require_resume_file(args.value("resume"), ".flck")?;
    if args.has("sample") {
        check_temp(args.get("temp", 0.8))?; // before hours of training, not after
    }
    check_lr(args.get("lr", 1e-4))?;
    check_epochs(args.get("epochs", 3), false)?;
    check_batch_threads(args.get("batch", 8), args.get("threads", 0))?;
    check_regularizers(
        args.get("dropout", 0.0),
        args.get("weight_decay", 0.0),
        args.get("clip", 1.0),
    )?;
    Ok(())
}

/// The fine-tuning hyperparameters, read from the flags.
pub(super) struct Hyper {
    pub(super) epochs: usize,
    pub(super) lr: f32,
    pub(super) batch: usize,
    pub(super) seq: usize,
    pub(super) weight_decay: f32,
    pub(super) dropout: f32,
    pub(super) clip: f32,
    pub(super) warmup: u64,
    pub(super) qat: bool,
    pub(super) seed: u64,
    pub(super) threads: usize,
    pub(super) num_windows: usize,
    pub(super) steps_per_epoch: u64,
}

impl Hyper {
    /// Read and check them for a model of `context_len` and a corpus of `n_tokens`.
    pub(super) fn from_args(
        args: &Args,
        context_len: usize,
        n_tokens: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let epochs: usize = args.get("epochs", 3);
        let lr: f32 = args.get("lr", 1e-4);
        check_lr(lr)?;
        let batch: usize = args.get("batch", 8);
        let seq: usize = args.get("seq", 64).min(context_len).max(2);
        let weight_decay: f32 = args.get("weight_decay", 0.0);
        let dropout: f32 = args.get("dropout", 0.0);
        let clip: f32 = args.get("clip", 1.0);
        let warmup: u64 = args.get("warmup", 0);
        let qat = args.has("qat");
        let seed: u64 = args.get("seed", 1337);
        let threads_req: usize = args.get("threads", 0);
        let threads = if threads_req == 0 {
            ferrum_core::num_threads()
        } else {
            threads_req
        };

        if n_tokens < seq {
            return Err(format!(
                "corpus has {n_tokens} tokens but --seq is {seq}; supply more text or a smaller --seq"
            )
            .into());
        }
        let num_windows = n_tokens - seq + 1;
        let steps_per_epoch = num_windows.div_ceil(batch.max(1)) as u64;
        Ok(Self {
            epochs,
            lr,
            batch,
            seq,
            weight_decay,
            dropout,
            clip,
            warmup,
            qat,
            seed,
            threads,
            num_windows,
            steps_per_epoch,
        })
    }
}
