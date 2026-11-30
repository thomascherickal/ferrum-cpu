//! Weight tying: LM head kept equal to the transposed token embedding.
use crate::train_transformer::TransformerNet;

impl TransformerNet {
    /// Enable or disable weight tying between the token embedding and the LM
    /// head (T9). When enabled, [`TransformerNet::sync_tied_head`] mirrors the
    /// embedding into the head before each step and
    /// [`TransformerNet::fold_tied_head_grad`] sums the head gradient back into
    /// the embedding, so the two share parameters.
    pub fn set_weight_tying(&mut self, enabled: bool) {
        self.tie_weights = enabled;
        if enabled {
            self.sync_tied_head();
        }
    }

    /// Whether the LM head is tied to the token embedding.
    pub fn weight_tying(&self) -> bool {
        self.tie_weights
    }

    /// Copy `tok_embᵀ` into the LM-head weight so the head mirrors the embedding
    /// (no-op unless weight tying is enabled). Called before each forward.
    pub fn sync_tied_head(&mut self) {
        if !self.tie_weights {
            return;
        }
        let (vocab, embed) = (self.vocab_size, self.embed_dim);
        // head_w is [embed, vocab] = transpose of tok_emb [vocab, embed].
        for e in 0..embed {
            for v in 0..vocab {
                self.head_w.data.data[e * vocab + v] = self.tok_emb.data.data[v * embed + e];
            }
        }
    }

    /// Fold the LM-head gradient into the token-embedding gradient
    /// (`tok_emb.grad += head_w.gradᵀ`) so the shared parameter receives both
    /// contributions, then zero the head gradient so the redundant head copy is
    /// not stepped independently. No-op unless weight tying is enabled.
    pub fn fold_tied_head_grad(&mut self) {
        if !self.tie_weights {
            return;
        }
        let (vocab, embed) = (self.vocab_size, self.embed_dim);
        for e in 0..embed {
            for v in 0..vocab {
                self.tok_emb.grad.data[v * embed + e] += self.head_w.grad.data[e * vocab + v];
                self.head_w.grad.data[e * vocab + v] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests;
