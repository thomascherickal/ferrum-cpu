use super::*;

impl Layer for Embedding {
    fn num_params(&self) -> usize {
        self.token_weight.numel() + self.pos_weight.numel()
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        // Input has shape [B, T] (where T is sequence length)
        let (batch, seq_len) = match input.shape.as_slice() {
            [s] => (1, *s),
            [b, s] => (*b, *s),
            _ => {
                return Err(InferError::DimMismatch(
                    "Embedding expects rank-1 or rank-2 inputs".into(),
                ))
            }
        };
        if seq_len > self.max_seq_len {
            return Err(InferError::DimMismatch(format!(
                "Sequence length {} exceeds max_seq_len {}",
                seq_len, self.max_seq_len
            )));
        }
        vprintln!(
            "[layer::Embedding::forward] batch={}, seq_len={}, vocab={}, dim={}",
            batch,
            seq_len,
            self.vocab_size,
            self.embedding_dim
        );

        let out_cols = self.embedding_dim;
        let mut out_data = vec![0.0f32; batch * seq_len * out_cols];
        for b in 0..batch {
            for t in 0..seq_len {
                let raw = input.data[b * seq_len + t].round();
                // `as usize` saturates: a negative or NaN id would silently become token 0.
                if raw.is_nan() || raw < 0.0 || raw as usize >= self.vocab_size {
                    return Err(InferError::DimMismatch(format!(
                        "Token index {} out of bounds for vocab_size {}",
                        input.data[b * seq_len + t],
                        self.vocab_size
                    )));
                }
                let tok_idx = raw as usize;
                let tok_base = tok_idx * self.embedding_dim;
                let pos_base = t * self.embedding_dim;
                let out_base = (b * seq_len + t) * self.embedding_dim;
                for d in 0..self.embedding_dim {
                    out_data[out_base + d] =
                        self.token_weight.data[tok_base + d] + self.pos_weight.data[pos_base + d];
                }
            }
        }
        if verbose::is_verbose() {
            let (vmin, vmax, vmean) = verbose::stats(&out_data);
            vprintln!("[layer::Embedding::forward]   output=[{},{}], stats: min={:.6}, max={:.6}, mean={:.6}",
                batch * seq_len, out_cols, vmin, vmax, vmean);
        }
        Tensor::matrix(batch * seq_len, out_cols, out_data)
    }
    fn name(&self) -> String {
        format!(
            "Embedding(vocab={}, dim={})",
            self.vocab_size, self.embedding_dim
        )
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}
