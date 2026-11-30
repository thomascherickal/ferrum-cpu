use super::*;

/// Train 5 steps on `RESUME_CORPUS` recording `id`, return the checkpoint path.
pub(in super::super) fn short_run(name: &str, id: Option<&str>) -> String {
    let ckpt = scratch_ckpt(name);
    let cfg = TransformerConfig {
        max_tokens: 5 * 4 * 8,
        corpus_id: id.map(String::from),
        ..resume_cfg(&ckpt)
    };
    GenerativeSLM::train_transformer_config(
        &RESUME_CORPUS.repeat(40),
        &cfg,
        &mut Rng::new(1),
        crate::slm::test_support::ignore_progress,
    )
    .unwrap();
    ckpt
}

pub(in super::super) fn resume_with(
    ckpt: &str,
    id: Option<&str>,
) -> crate::error::Result<GenerativeSLM> {
    let cfg = TransformerConfig {
        resume: true,
        max_tokens: 8 * 4 * 8,
        corpus_id: id.map(String::from),
        ..resume_cfg(ckpt)
    };
    GenerativeSLM::train_transformer_config(
        &RESUME_CORPUS.repeat(40),
        &cfg,
        &mut Rng::new(1),
        crate::slm::test_support::ignore_progress,
    )
}

pub(in super::super) fn saved_id(ckpt: &str) -> Option<String> {
    let (net, _) = TransformerNet::load_checkpoint(&std::fs::read(ckpt).unwrap()).unwrap();
    net.corpus_id
}

/// A `metrics_csv` sink whose writes fail, like a full disk.
pub(in super::super) struct FullDisk;

impl std::io::Write for FullDisk {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk full"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Resume `ckpt` with `edit` applied to the config the checkpoint was written under.
pub(in super::super) fn resume_edited(
    ckpt: &str,
    edit: impl Fn(&mut TransformerConfig),
) -> crate::error::Result<GenerativeSLM> {
    let mut cfg = TransformerConfig {
        resume: true,
        max_tokens: 8 * 4 * 8,
        ..resume_cfg(ckpt)
    };
    edit(&mut cfg);
    GenerativeSLM::train_transformer_config(
        &RESUME_CORPUS.repeat(40),
        &cfg,
        &mut Rng::new(1),
        crate::slm::test_support::ignore_progress,
    )
}

/// Five copies of the corpus at batch 2: the stride grid's random phase makes the epochs
/// 5, 5, 6 and 5 steps long against an estimate of 6, so `step / steps_per_epoch` alone
/// misplaces a checkpoint inside its epoch. Dropout draws from the RNG on every step.
pub(in super::super) fn drift_cfg(ckpt: &str) -> TransformerConfig {
    TransformerConfig {
        batch_size: 2,
        epochs: 4,
        dropout: 0.1,
        checkpoint_every: 0,
        ..resume_cfg(ckpt)
    }
}
