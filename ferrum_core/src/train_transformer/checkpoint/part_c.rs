use super::*;

impl TransformerNet {
    /// Reject a checkpoint whose header dims do not account for exactly the
    /// tensors it carries (`dims` = vocab, context, embed, heads, hidden,
    /// blocks). Runs before any header-sized allocation.
    pub(super) fn check_header(g: &crate::gguf::Gguf, dims: [usize; 6]) -> Result<()> {
        let bad = || InferError::Format("checkpoint header does not match its tensors".into());
        let [vocab, ctx, embed, heads, hidden, blocks] = dims;
        if dims.contains(&0) || !embed.is_multiple_of(heads) {
            return Err(bad());
        }
        // 5 non-block params (2 embeddings, final LN scale + shift, head).
        let n_params = blocks
            .checked_mul(Self::BLOCK_PARAMS)
            .and_then(|b| b.checked_add(5))
            .ok_or_else(bad)?;
        if n_params.checked_mul(3) != Some(g.tensors.len()) {
            return Err(bad());
        }
        let lens = Self::param_lens(vocab, ctx, embed, hidden, blocks).ok_or_else(bad)?;
        // Exactly `p{i}.{data,m,v}`, F32, of the expected length. With the
        // count check above and distinct names, this accounts for every
        // tensor, so (non-overlapping, in-file) extents bound what `new` may
        // allocate by the file size.
        let by_name: std::collections::HashMap<&str, &crate::gguf::TensorInfo> =
            g.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        for (i, &len) in lens.iter().enumerate() {
            for s in ["data", "m", "v"] {
                match by_name.get(format!("p{i}.{s}").as_str()) {
                    Some(t) if t.ggml_type == crate::gguf::GGML_F32 && t.dims == [len as u64] => {}
                    _ => return Err(bad()),
                }
            }
        }
        Ok(())
    }

    /// Rebuild a net and RNG from [`TransformerNet::save_checkpoint`] bytes,
    /// restoring weights, Adam moments, optimizer timestep, and RNG state so
    /// training resumes deterministically. Pre-GGUF (`FCKP`) checkpoints are
    /// rejected with a pointed error.
    pub fn load_checkpoint(bytes: &[u8]) -> Result<(Self, Rng)> {
        Self::from_checkpoint(ckpt::open(bytes, b"FCKP", "ferrum-checkpoint")?)
    }

    /// [`TransformerNet::load_checkpoint`] taking ownership of the bytes (no copy).
    pub fn load_checkpoint_from_vec(bytes: Vec<u8>) -> Result<(Self, Rng)> {
        Self::from_checkpoint(ckpt::open_owned(bytes, b"FCKP", "ferrum-checkpoint")?)
    }

    pub(super) fn from_checkpoint(g: crate::gguf::Gguf) -> Result<(Self, Rng)> {
        let n = |k| ckpt::get_usize(&g, k);
        let (vocab, ctx, embed) = (n("vocab")?, n("context")?, n("embed")?);
        let (heads, hidden, blocks) = (n("heads")?, n("hidden")?, n("blocks")?);
        // The header must be consistent with the (file-bounded) tensors before
        // `new` allocates anything sized by it.
        Self::check_header(&g, [vocab, ctx, embed, heads, hidden, blocks])?;
        let mut seed_rng = Rng::new(1); // throwaway: param data is overwritten
        let mut net = TransformerNet::new(vocab, ctx, embed, heads, hidden, blocks, &mut seed_rng)?;
        net.qat = ckpt::get_bool(&g, "qat")?;
        net.tie_weights = ckpt::get_bool(&g, "tie")?;
        net.step_t = ckpt::get_u64(&g, "step")?;
        let rng_state = ckpt::get_u64(&g, "rng")?;
        net.epoch_start = EpochStart::read(&g, net.step_t)?;
        net.corpus_id = ckpt::get_str(&g, "corpus_id")?;
        net.run_settings = RunSettings::read(&g)?;
        for (i, p) in net.params_mut_all().into_iter().enumerate() {
            // m and v share the parameter's shape, so each is the same length.
            let len = p.data.data.len();
            p.data.data = ckpt::get_f32(&g, &format!("p{i}.data"), len)?;
            p.m.data = ckpt::get_f32(&g, &format!("p{i}.m"), len)?;
            p.v.data = ckpt::get_f32(&g, &format!("p{i}.v"), len)?;
        }
        Ok((net, Rng::from_state(rng_state)))
    }
}
