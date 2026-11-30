use super::*;

/// The model shape recorded in (and checked against) a checkpoint.
pub(super) fn shape_keys_of(c: &LlamaConfig) -> [(&'static str, usize); 7] {
    [
        ("vocab", c.vocab_size),
        ("model_dim", c.model_dim),
        ("layers", c.n_layers),
        ("heads", c.n_heads),
        ("kv_heads", c.n_kv_heads),
        ("head_dim", c.head_dim),
        ("ffn", c.ffn_dim),
    ]
}

/// A parameter slot with nothing to train (a placeholder bias, see
/// `params::bias_ref`, or the LM head of a tied-embedding model) is stored as an
/// empty tensor. Data in such a slot means an older Ferrum trained it, which the
/// source architecture cannot represent: name the cause instead of a bare shape
/// error.
pub(super) fn check_no_placeholder_biases(
    g: &crate::gguf::Gguf,
    lens: &[usize],
    tied_head: bool,
) -> Result<()> {
    for (i, _) in lens.iter().enumerate().filter(|(_, &n)| n == 0) {
        let name = format!("p{i}.data");
        if g.tensor(&name).is_some_and(|t| t.dims != [0u64]) {
            if tied_head && i + 2 == lens.len() {
                return Err(InferError::Format(format!(
                    "checkpoint tensor '{name}' holds a separately trained LM head, but this \
                     model has tied embeddings (its GGUF has no output.weight): the checkpoint \
                     was written by an older Ferrum that trained the head independently of the \
                     embedding, which cannot be exported. Re-run finetune-gguf to make a new \
                     checkpoint"
                )));
            }
            return Err(InferError::Format(format!(
                "checkpoint tensor '{name}' holds a bias this model does not have (its GGUF \
                 has no such bias tensor): the checkpoint was written by an older Ferrum \
                 that trained placeholder biases, which cannot be exported. Re-run \
                 finetune-gguf to make a new checkpoint"
            )));
        }
    }
    Ok(())
}

/// Overlay a fine-tune checkpoint's f32 master **weights** onto `model` without
/// a [`LlamaTrainer`]: no gradient buffers or Adam-moment copies are allocated
/// and no flat f32 vectors are built (the optimizer state in the file is
/// skipped), so applying a checkpoint for inference or export peaks at the
/// model plus the checkpoint bytes plus one parameter, instead of 4x the model
/// plus twice the checkpoint. The bytes are parsed in place. The shape, the
/// scalars a trainer would restore, and every weight tensor are validated
/// before the first weight is written, so a bad checkpoint leaves `model`
/// untouched. Like the trainer, it needs f32 projections.
pub fn apply_checkpoint_weights(model: &mut LlamaModel, bytes: Vec<u8>) -> Result<()> {
    ensure_f32_weights(model)?;
    let g = ckpt::open_owned(bytes, b"FLCK", "ferrum-llama-checkpoint")?;
    for (k, want) in shape_keys_of(&model.cfg) {
        if ckpt::get_usize(&g, k)? != want {
            return Err(InferError::Format(
                "checkpoint shape does not match this model".into(),
            ));
        }
    }
    // The same scalars a full restore reads: a malformed file fails alike.
    ckpt::get_bool(&g, "qat")?;
    let step = ckpt::get_u64(&g, "step")?;
    ckpt::get_u64(&g, "rng")?;
    RunState::read(&g, step)?;
    let tied = model.tied_head;
    let mut targets = param_data_mut(model);
    check_no_placeholder_biases(
        &g,
        &targets.iter().map(|s| s.len()).collect::<Vec<_>>(),
        tied,
    )?;
    for (i, s) in targets.iter().enumerate() {
        ckpt::f32_tensor(&g, &format!("p{i}.data"), s.len())?;
    }
    for (i, s) in targets.iter_mut().enumerate() {
        let t = ckpt::f32_tensor(&g, &format!("p{i}.data"), s.len())?;
        s.copy_from_slice(&g.dequantize(t)?);
    }
    drop(targets);
    model.sync_tied_head();
    Ok(())
}
