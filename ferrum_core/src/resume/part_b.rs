use super::*;

impl RunSettings {
    pub(crate) fn write(&self, b: &mut crate::gguf_write::GgufBuilder) {
        ckpt::put_u64s(b, "batch_size", &[self.batch]);
        ckpt::put_u64s(b, "window_stride", &[self.stride]);
        ckpt::put_u64s(
            b,
            "lr_settings",
            &[
                self.lr.to_bits() as u64,
                self.cosine as u64,
                self.warmup,
                self.clip.to_bits() as u64,
                self.weight_decay.to_bits() as u64,
                self.dropout.to_bits() as u64,
            ],
        );
    }

    /// `None` for a checkpoint older than the keys; an error for a malformed one.
    pub(crate) fn read(g: &crate::gguf::Gguf) -> Result<Option<Self>> {
        let one = |k: &str| read_one(g, k);
        let (Some(batch), Some(stride)) = (one("batch_size")?, one("window_stride")?) else {
            return Ok(None);
        };
        let Some(&[lr, cosine, warmup, clip, wd, dropout]) = ckpt::get_u64s(g, "lr_settings")?
        else {
            return Ok(None);
        };
        let f = |bits: u64| f32::from_bits(bits as u32);
        Ok(Some(Self {
            batch,
            stride,
            lr: f(lr),
            cosine: cosine != 0,
            warmup,
            clip: f(clip),
            weight_decay: f(wd),
            dropout: f(dropout),
        }))
    }

    /// Compare a checkpoint's settings (`self`) with this run's. `Err` names a changed batch
    /// or stride; `Ok` lists the changed learning-rate settings, one `note:` line.
    pub(crate) fn compare(&self, now: &Self) -> Result<Option<String>> {
        refuse_changed("batch", self.batch, now.batch)?;
        refuse_changed("stride", self.stride, now.stride)?;
        let mut changed = Vec::new();
        let mut diff = |name: &str, was: String, is: String, same: bool| {
            if !same {
                changed.push(format!("{name} {was} -> {is}"));
            }
        };
        diff(
            "lr",
            self.lr.to_string(),
            now.lr.to_string(),
            self.lr.to_bits() == now.lr.to_bits(),
        );
        diff(
            "cosine",
            self.cosine.to_string(),
            now.cosine.to_string(),
            self.cosine == now.cosine,
        );
        diff(
            "warmup",
            self.warmup.to_string(),
            now.warmup.to_string(),
            self.warmup == now.warmup,
        );
        diff(
            "clip",
            self.clip.to_string(),
            now.clip.to_string(),
            self.clip.to_bits() == now.clip.to_bits(),
        );
        diff(
            "weight_decay",
            self.weight_decay.to_string(),
            now.weight_decay.to_string(),
            self.weight_decay.to_bits() == now.weight_decay.to_bits(),
        );
        diff(
            "dropout",
            self.dropout.to_string(),
            now.dropout.to_string(),
            self.dropout.to_bits() == now.dropout.to_bits(),
        );
        Ok((!changed.is_empty()).then(|| {
            format!(
                "note: training settings changed since the checkpoint was written ({}); the \
                 resumed run will not match an uninterrupted one",
                changed.join(", ")
            )
        }))
    }
}
