use super::*;

/// Embedding table mapping token IDs and positional indices to continuous vectors.
pub struct Embedding {
    /// Token embedding table.
    pub token_weight: Tensor, // Shape [vocab_size, embedding_dim]
    /// Learned positional embedding table.
    pub pos_weight: Tensor, // Shape [max_seq_len, embedding_dim]
    pub(super) vocab_size: usize,
    pub(super) max_seq_len: usize,
    pub(super) embedding_dim: usize,
}

impl Embedding {
    /// Build from row-major `[vocab_size, embedding_dim]` token and `[max_seq_len, embedding_dim]` position weights; errors with `ShapeMismatch` if either length is wrong.
    pub fn new(
        vocab_size: usize,
        max_seq_len: usize,
        embedding_dim: usize,
        token_weight: Vec<f32>,
        pos_weight: Vec<f32>,
    ) -> Result<Self> {
        if token_weight.len() != vocab_size * embedding_dim {
            return Err(InferError::ShapeMismatch {
                expected: vocab_size * embedding_dim,
                got: token_weight.len(),
            });
        }
        if pos_weight.len() != max_seq_len * embedding_dim {
            return Err(InferError::ShapeMismatch {
                expected: max_seq_len * embedding_dim,
                got: pos_weight.len(),
            });
        }
        vprintln!(
            "[layer::Embedding::new] vocab={}, max_seq={}, dim={}",
            vocab_size,
            max_seq_len,
            embedding_dim
        );
        Ok(Self {
            token_weight: Tensor::matrix(vocab_size, embedding_dim, token_weight)?,
            pos_weight: Tensor::matrix(max_seq_len, embedding_dim, pos_weight)?,
            vocab_size,
            max_seq_len,
            embedding_dim,
        })
    }

    /// Number of token rows in the table.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    /// Number of positional rows (the longest sequence supported).
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    /// Width of each embedding vector.
    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Embed a single token at a given sequence position → [1, embedding_dim].
    /// Used by the incremental (KV-cached) generation path.
    pub fn embed_one(&self, token: usize, pos: usize) -> Result<Tensor> {
        if token >= self.vocab_size {
            return Err(InferError::DimMismatch(format!(
                "Token index {} out of bounds for vocab_size {}",
                token, self.vocab_size
            )));
        }
        if pos >= self.max_seq_len {
            return Err(InferError::DimMismatch(format!(
                "Position {} exceeds max_seq_len {}",
                pos, self.max_seq_len
            )));
        }
        let d = self.embedding_dim;
        let tok_base = token * d;
        let pos_base = pos * d;
        let data: Vec<f32> = (0..d)
            .map(|i| self.token_weight.data[tok_base + i] + self.pos_weight.data[pos_base + i])
            .collect();
        Tensor::matrix(1, d, data)
    }
}
