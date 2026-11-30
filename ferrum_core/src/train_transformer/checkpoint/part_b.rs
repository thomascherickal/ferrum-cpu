use super::*;

impl TransformerNet {
    /// Read just the header of [`TransformerNet::save_checkpoint`] bytes (no weights are decoded),
    /// e.g. to tell the user which architecture a `--resume` will really use.
    pub fn checkpoint_info(bytes: Vec<u8>) -> Result<CheckpointInfo> {
        let g = ckpt::open_owned(bytes, b"FCKP", "ferrum-checkpoint")?;
        let n = |k| ckpt::get_usize(&g, k);
        let info = CheckpointInfo {
            vocab: n("vocab")?,
            context: n("context")?,
            embed: n("embed")?,
            heads: n("heads")?,
            hidden: n("hidden")?,
            blocks: n("blocks")?,
            step: ckpt::get_u64(&g, "step")?,
        };
        let dims = [
            info.vocab,
            info.context,
            info.embed,
            info.heads,
            info.hidden,
            info.blocks,
        ];
        Self::check_header(&g, dims)?;
        Ok(info)
    }

    /// Serialize the **full training state** (T6): architecture, QAT/tying
    /// flags, optimizer timestep, the supplied RNG's state, the current epoch's start when a
    /// config-driven run is under way (so a resume replays the rest of its window order), and every
    /// parameter's weights *and* Adam moment buffers (`m`, `v`). Pair with
    /// [`TransformerNet::load_checkpoint`] to resume an interrupted run exactly
    /// where it stopped — unlike a finished-model save, this preserves the
    /// optimizer state so momentum/adaptive scales are not lost.
    ///
    /// (The learning-rate schedule and grad-clip threshold are training-driver
    /// settings, not weights; re-apply them on the resumed net.)
    pub fn save_checkpoint(&self, rng: &Rng) -> Vec<u8> {
        let mut b = ckpt::begin("ferrum-checkpoint");
        for (k, v) in [
            ("vocab", self.vocab_size),
            ("context", self.context_len),
            ("embed", self.embed_dim),
            ("heads", self.num_heads),
            ("hidden", self.hidden_dim()),
            ("blocks", self.blocks.len()),
        ] {
            ckpt::put_u32(&mut b, k, v);
        }
        ckpt::put_bool(&mut b, "qat", self.qat);
        ckpt::put_bool(&mut b, "tie", self.tie_weights);
        ckpt::put_u64(&mut b, "step", self.step_t);
        ckpt::put_u64(&mut b, "rng", rng.state());
        if let Some(id) = &self.corpus_id {
            ckpt::put_str(&mut b, "corpus_id", id);
        }
        if let Some(r) = &self.run_settings {
            r.write(&mut b);
        }
        if let Some(e) = self.epoch_start {
            e.write(&mut b);
        }
        for (i, p) in self.params_all().into_iter().enumerate() {
            ckpt::put_param(&mut b, i, &p.data.data, &p.m.data, &p.v.data);
        }
        b.into_bytes()
    }
}
