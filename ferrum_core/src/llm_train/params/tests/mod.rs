use crate::llm::LlamaModel;
use crate::llm_train::checkpoint::apply_checkpoint_weights;
use crate::llm_train::test_support::{lin, tiny, trained_trainer};
use crate::llm_train::LlamaTrainer;
use crate::rng::Rng;

/// `tiny` with every bias a placeholder, as imported from a bias-free GGUF.
fn bias_free_tiny() -> LlamaModel {
    let mut m = tiny(6, 8, 2, 2, 16, 2);
    for b in &mut m.blocks {
        for l in [
            &mut b.attn.wq,
            &mut b.attn.wk,
            &mut b.attn.wv,
            &mut b.attn.wo,
            &mut b.ffn.gate,
            &mut b.ffn.up,
            &mut b.ffn.down,
        ] {
            *l = std::mem::replace(l, lin(1, 1, 0)).into_bias_free();
        }
    }
    m.lm_head = std::mem::replace(&mut m.lm_head, lin(1, 1, 0)).into_bias_free();
    m
}

/// `tiny` with the head tied to the embedding, as imported from a GGUF
/// without `output.weight`.
fn tied_tiny() -> LlamaModel {
    let mut m = tiny(6, 8, 2, 2, 16, 2);
    m.tied_head = true;
    m.sync_tied_head();
    m
}

mod part_a;
mod part_b;
