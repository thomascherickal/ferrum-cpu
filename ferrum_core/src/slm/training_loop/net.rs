//! Building the training net, fresh or resumed from a checkpoint.
use crate::error::{InferError, Result};
use crate::rng::Rng;
use crate::slm::config::TransformerConfig;
use crate::train_transformer::checkpoint::RunSettings;
use crate::train_transformer::TransformerNet;

/// A fresh (or checkpoint-resumed) training net configured from `cfg`.
pub(in crate::slm) fn prepare_net(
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
