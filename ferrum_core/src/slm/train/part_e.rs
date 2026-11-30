use super::*;

impl GenerativeSLM {
    /// The epoch loop shared by the validated trainers (text and token file): trains over
    /// `source`, scores each epoch's model with `eval` on the held-out data, keeps the best
    /// and stops early after `val.patience` epochs without improvement.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn validated_loop<S: TokenSource>(
        tc: &LmTokens,
        source: &mut S,
        cfg: &TransformerConfig,
        threads: usize,
        val: &ValidationConfig,
        rng: &mut Rng,
        eval: &dyn Fn(&Self) -> Result<Evaluation>,
        progress_callback: &mut dyn FnMut(&ValidationProgress),
    ) -> Result<Self> {
        let mut net = prepare_net(cfg, tc.vocab_size, rng)?;
        let mut best: Option<Self> = None;
        let mut best_ce = f32::INFINITY;
        let mut stale = 0usize;
        // A resumed model is the incumbent: later epochs must beat its score.
        if net.step_count() > 0 {
            let candidate = Self::build_transformer_slm(&net, tc)?;
            best_ce = eval(&candidate)?.cross_entropy;
            best = Some(candidate);
        }

        run_training(
            &mut net,
            source,
            cfg,
            threads,
            rng,
            &mut |net, ep, train_loss| {
                // Score the in-progress model on the held-out split.
                let candidate = Self::build_transformer_slm(net, tc)?;
                let ev = eval(&candidate)?;

                let is_best = ev.cross_entropy < best_ce;
                if is_best {
                    best_ce = ev.cross_entropy;
                    best = Some(candidate);
                    stale = 0;
                } else {
                    stale += 1;
                }

                progress_callback(&ValidationProgress {
                    epoch: ep,
                    train_loss,
                    val: ev,
                    is_best,
                });

                if val.patience > 0 && stale >= val.patience {
                    vprintln!("[slm::train_validated] early stop at epoch {ep} (no val improvement for {} epochs)", stale);
                    return Ok(false);
                }
                Ok(true)
            },
        )?;

        // `best` is set unless zero epochs ran: epoch 1 improves on +inf.
        best.ok_or_else(|| InferError::DimMismatch("training ran zero epochs".into()))
    }
}

/// [`TransformerConfig`] for the positional (legacy) training API: stride 1,
/// so those entry points keep their original per-epoch semantics.
#[allow(clippy::too_many_arguments)]
pub(super) fn legacy_config(
    context_len: usize,
    embed_dim: usize,
    num_heads: usize,
    num_blocks: usize,
    hidden_dim: usize,
    epochs: usize,
    lr: f32,
    batch_size: usize,
    vocab_size: usize,
) -> TransformerConfig {
    TransformerConfig {
        context_len,
        embed_dim,
        num_heads,
        num_blocks,
        hidden_dim,
        epochs,
        lr,
        batch_size,
        vocab_size,
        window_stride: 1,
        ..TransformerConfig::default()
    }
}
