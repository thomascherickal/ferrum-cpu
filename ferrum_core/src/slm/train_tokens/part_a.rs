use super::*;

/// What the model needs to know about the corpus (everything except the ids, which stay on
/// disk). Refuses a token file made with another tokenizer or one too short for a window.
pub(super) fn describe(
    tokens: &TokenFile,
    tok: &ByteBpeTokenizer,
    context_len: usize,
) -> Result<LmTokens> {
    if tokens.vocab_size() != tok.vocab_size() {
        return Err(InferError::DimMismatch(format!(
            "the token file has a vocabulary of {} but the tokenizer has {}: it is not the \
             tokenizer the tokens were made with",
            tokens.vocab_size(),
            tok.vocab_size()
        )));
    }
    if tokens.len() < context_len + 1 {
        return Err(InferError::DimMismatch(
            "the token file must hold more tokens than the context window".into(),
        ));
    }
    Ok(LmTokens {
        tokens: Vec::new(),
        vocab_size: tok.vocab_size(),
        class_names: Vec::new(),
        tokenizer_state: tok.encode_state(),
    })
}

pub(super) fn resolve_threads(threads: usize) -> usize {
    if threads == 0 {
        crate::parallel::num_threads()
    } else {
        threads
    }
}

impl GenerativeSLM {
    /// [`GenerativeSLM::train_transformer_config_threaded`] over a [`TokenFile`] made with
    /// `tok` (`threads`: `0` = auto, `1` = serial). Only the windows of the current minibatch
    /// are in memory. The caller compares the tokenizer file's sha256 with
    /// [`TokenFile::tokenizer_sha256`]; here the vocabulary sizes must agree.
    pub fn train_transformer_tokens<F>(
        tokens: &mut TokenFile,
        tok: &ByteBpeTokenizer,
        cfg: &TransformerConfig,
        threads: usize,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(usize, f32),
    {
        let tc = describe(tokens, tok, cfg.context_len)?;
        let mut net = prepare_net(cfg, tc.vocab_size, rng)?;
        run_training(
            &mut net,
            tokens,
            cfg,
            resolve_threads(threads),
            rng,
            &mut |_, ep, loss| {
                progress_callback(ep, loss);
                Ok(true)
            },
        )?;
        Self::build_transformer_slm(&net, &tc)
    }

    /// [`GenerativeSLM::train_transformer_config_validated`] over a [`TokenFile`]. The tail
    /// `val.val_fraction` of the **tokens** (rounded, at least one) is held out and the head
    /// is trained on; the in-memory path splits the text by characters and refits the
    /// tokenizer on the head, which a fixed token file cannot do. The held-out tail is read
    /// into memory (8 bytes per token), so keep the fraction small for a huge corpus.
    pub fn train_transformer_tokens_validated<F>(
        tokens: &mut TokenFile,
        tok: &ByteBpeTokenizer,
        cfg: &TransformerConfig,
        threads: usize,
        val: &ValidationConfig,
        rng: &mut Rng,
        mut progress_callback: F,
    ) -> Result<Self>
    where
        F: FnMut(&ValidationProgress),
    {
        Self::train_tokens_validated_dyn(
            tokens,
            tok,
            cfg,
            threads,
            val,
            rng,
            &mut progress_callback,
        )
    }
}
