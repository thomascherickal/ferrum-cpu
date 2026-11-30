use super::*;

impl LlamaTrainer {
    /// Serialize the full **optimizer state**: a shape header, the QAT flag, the
    /// step counter, the supplied RNG's state, the run's optional keys (corpus id,
    /// batch, window and learning-rate settings when [`LlamaTrainer::begin_run`] set
    /// them, and where the current epoch began), and every parameter's weights and
    /// both Adam moments. Pair with [`LlamaTrainer::load_checkpoint_into`] on a
    /// freshly-loaded base model of the same shape to resume exactly.
    pub fn save_checkpoint(&self, rng: &Rng) -> Vec<u8> {
        let mut b = ckpt::begin("ferrum-llama-checkpoint");
        for (k, v) in self.shape_keys() {
            ckpt::put_u32(&mut b, k, v);
        }
        ckpt::put_bool(&mut b, "qat", self.qat);
        ckpt::put_u64(&mut b, "step", self.step_t);
        ckpt::put_u64(&mut b, "rng", rng.state());
        self.run.write(&mut b);
        let (data, m, v) = (
            param_data_ref(&self.model),
            self.m.slices(),
            self.v.slices(),
        );
        for (i, ((d, m), v)) in data.into_iter().zip(m).zip(v).enumerate() {
            ckpt::put_param(&mut b, i, d, m, v);
        }
        b.into_bytes()
    }

    /// The model shape recorded in (and checked against) a checkpoint.
    pub(super) fn shape_keys(&self) -> [(&'static str, usize); 7] {
        shape_keys_of(&self.model.cfg)
    }

    #[cfg(test)]
    pub(in super::super) fn model_flat(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for s in param_data_ref(&self.model) {
            out.extend_from_slice(s);
        }
        out
    }

    /// Restore weights, Adam moments, step counter, QAT flag, and RNG state from
    /// [`LlamaTrainer::save_checkpoint`] bytes into `self` (which must already
    /// hold a model of the matching shape). Returns the restored RNG. Nothing is
    /// modified unless the whole checkpoint validates.
    pub fn load_checkpoint_into(&mut self, bytes: &[u8]) -> Result<Rng> {
        self.apply_checkpoint(ckpt::open(bytes, b"FLCK", "ferrum-llama-checkpoint")?)
    }

    /// [`LlamaTrainer::load_checkpoint_into`] taking ownership of the bytes: a
    /// checkpoint just read from disk is parsed in place instead of copied
    /// (a 2 GB `.flck` otherwise peaks one file's size higher).
    pub fn load_checkpoint_from_vec(&mut self, bytes: Vec<u8>) -> Result<Rng> {
        self.apply_checkpoint(ckpt::open_owned(bytes, b"FLCK", "ferrum-llama-checkpoint")?)
    }

    pub(super) fn apply_checkpoint(&mut self, g: crate::gguf::Gguf) -> Result<Rng> {
        for (k, want) in self.shape_keys() {
            if ckpt::get_usize(&g, k)? != want {
                return Err(InferError::Format(
                    "checkpoint shape does not match this model".into(),
                ));
            }
        }
        let qat = ckpt::get_bool(&g, "qat")?;
        let step_t = ckpt::get_u64(&g, "step")?;
        let rng_state = ckpt::get_u64(&g, "rng")?;
        let run = RunState::read(&g, step_t)?;

        let lens: Vec<usize> = param_data_ref(&self.model)
            .iter()
            .map(|s| s.len())
            .collect();
        check_no_placeholder_biases(&g, &lens, self.model.tied_head)?;
        let read = |suffix: &str| -> Result<Vec<f32>> {
            let mut flat = Vec::with_capacity(self.num_params());
            for (i, &n) in lens.iter().enumerate() {
                flat.extend(ckpt::get_f32(&g, &format!("p{i}.{suffix}"), n)?);
            }
            Ok(flat)
        };
        let (wflat, mflat, vflat) = (read("data")?, read("m")?, read("v")?);

        self.qat = qat;
        self.step_t = step_t;
        self.run = run;
        let mut off = 0usize;
        for s in param_data_mut(&mut self.model) {
            let n = s.len();
            s.copy_from_slice(&wflat[off..off + n]);
            off += n;
        }
        self.m.load_flat(&mflat);
        self.v.load_flat(&vflat);
        self.model.sync_tied_head();
        Ok(Rng::from_state(rng_state))
    }
}
