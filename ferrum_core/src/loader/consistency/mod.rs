//! Cross-checks of SLM metadata against the decoded layers.
use crate::error::Result;
use crate::layer::{Embedding, Linear, TransformerBlock};
use crate::loader::bad;
use crate::meta::{ModelMetadata, TaskType};
use crate::model::Sequential;
use crate::tokenizer::ByteBpeTokenizer;

/// A token-ID SLM's metadata (read from the untrusted file) must describe the
/// layers it ships with (checked by [`GenerativeSLM::from_bytes`](crate::slm::GenerativeSLM::from_bytes);
/// the codec itself stays a generic layer-list reader): generation and scoring size their buffers by
/// `input_dim`, index logits by `output_dim` and the char table by
/// `class_names`, so a file whose metadata disagrees with its weights would
/// otherwise panic or over-allocate there instead of failing to load.
pub(crate) fn check_slm_consistency(model: &Sequential, meta: &ModelMetadata) -> Result<()> {
    if meta.task != TaskType::TransformerSLM {
        return Ok(());
    }
    let layers = model.layers();
    let emb = layers
        .iter()
        .find_map(|l| l.as_any().downcast_ref::<Embedding>())
        .ok_or_else(|| bad("token-ID SLM has no embedding layer".into()))?;
    let head = layers
        .iter()
        .rev()
        .find_map(|l| l.as_any().downcast_ref::<Linear>())
        .ok_or_else(|| bad("token-ID SLM has no output projection".into()))?;
    let (seq, vocab) = (emb.max_seq_len(), emb.vocab_size());
    let mismatch = |what: &str, got: usize, want: usize| {
        Err(bad(format!(
            "model metadata disagrees with its layers: {what} {got}, layers say {want}"
        )))
    };
    if meta.input_dim != seq {
        return mismatch("input_dim", meta.input_dim, seq);
    }
    if meta.output_dim != vocab {
        return mismatch("output_dim", meta.output_dim, vocab);
    }
    if head.out_features() != vocab {
        return mismatch("LM head width", head.out_features(), vocab);
    }
    for l in layers {
        if let Some(b) = l.as_any().downcast_ref::<TransformerBlock>() {
            if b.context_len() != seq {
                return mismatch("block context", b.context_len(), seq);
            }
        }
    }
    let table = if meta.tokenizer_state.is_empty() {
        meta.class_names.len()
    } else {
        ByteBpeTokenizer::from_state(&meta.tokenizer_state)?.vocab_size()
    };
    if table != vocab {
        return mismatch("tokenizer vocabulary", table, vocab);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
