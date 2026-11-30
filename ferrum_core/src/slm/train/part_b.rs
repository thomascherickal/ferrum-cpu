use super::*;

impl GenerativeSLM {
    /// Data-parallel [`GenerativeSLM::train_transformer_with_callback`]:
    /// `threads` worker threads split each minibatch and their gradients are
    /// reduced before each optimizer step (see
    /// [`crate::train_transformer::train_transformer_epoch_threaded`]).
    ///
    /// Pass `0` to auto-detect the machine's parallelism via
    /// [`crate::num_threads`]. `1` forces the serial path. Results are
    /// reproducible for a fixed `threads` value; the model is identical to the
    /// serial one when `threads` resolves to `1`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_transformer_threaded_with_callback<F>(
        corpus: &str,
        context_len: usize,
        embed_dim: usize,
        num_heads: usize,
        num_blocks: usize,
        hidden_dim: usize,
        epochs: usize,
        lr: f32,
        batch_size: usize,
        vocab_size: usize,
        threads: usize,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        let threads = if threads == 0 {
            crate::parallel::num_threads()
        } else {
            threads
        };
        let cfg = legacy_config(
            context_len,
            embed_dim,
            num_heads,
            num_blocks,
            hidden_dim,
            epochs,
            lr,
            batch_size,
            vocab_size,
        );
        Self::train_transformer_inner(corpus, &cfg, threads, rng, &mut progress_callback)
    }

    /// Shared implementation behind the serial and threaded transformer trainers.
    pub(super) fn train_transformer_inner(
        corpus: &str,
        cfg: &TransformerConfig,
        threads: usize,
        rng: &mut Rng,
        progress_callback: &mut dyn FnMut(usize, f32),
    ) -> Result<Self> {
        let tc = tokenize_for_lm_cfg(corpus, cfg)?;
        vprintln!("[slm::train_transformer] corpus={} tokens, vocab={}, bpe={}, ctx={}, dim={}, heads={}, blocks={}, hidden={}, threads={}",
            tc.tokens.len(), tc.vocab_size, !tc.tokenizer_state.is_empty(),
            cfg.context_len, cfg.embed_dim, cfg.num_heads, cfg.num_blocks, cfg.hidden_dim, threads);
        let mut net = prepare_net(cfg, tc.vocab_size, rng)?;
        run_training(
            &mut net,
            &mut tc.tokens.as_slice(),
            cfg,
            threads,
            rng,
            &mut |_, ep, loss| {
                progress_callback(ep, loss);
                Ok(true)
            },
        )?;
        Self::build_transformer_slm(&net, &tc)
    }
}
