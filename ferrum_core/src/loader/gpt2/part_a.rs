use super::*;

/// The layers of a model the GPT-2 codec can carry.
pub(in super::super) struct Gpt2Parts<'a> {
    pub(in super::super) emb: &'a Embedding,
    pub(in super::super) blocks: Vec<&'a TransformerBlock>,
    pub(in super::super) lnf: &'a LayerNorm,
    pub(in super::super) head: &'a Linear,
}

/// `Some` when `model` is a BPE transformer SLM in exactly GPT-2's shape:
/// `Embedding, TransformerBlock×N (N ≥ 1, uniform), LayerNorm, Linear (no
/// bias, vocab wide), Softmax`.
pub(in super::super) fn gpt2_parts<'a>(
    model: &'a Sequential,
    meta: &ModelMetadata,
) -> Option<Gpt2Parts<'a>> {
    let l = model.layers();
    if meta.task != TaskType::TransformerSLM || meta.tokenizer_state.is_empty() || l.len() < 5 {
        return None;
    }
    let n = l.len();
    let emb = l[0].as_any().downcast_ref::<Embedding>()?;
    let blocks = l[1..n - 3]
        .iter()
        .map(|b| b.as_any().downcast_ref::<TransformerBlock>())
        .collect::<Option<Vec<_>>>()?;
    let lnf = l[n - 3].as_any().downcast_ref::<LayerNorm>()?;
    let head = l[n - 2].as_any().downcast_ref::<Linear>()?;
    let soft = l[n - 1].as_any().downcast_ref::<ActivationLayer>()?;
    let (d, b0) = (emb.embedding_dim(), blocks[0]);
    let uniform = blocks.iter().all(|b| {
        b.context_len() == emb.max_seq_len()
            && b.embedding_dim() == d
            && b.num_heads() == b0.num_heads()
            && b.hidden_dim() == b0.hidden_dim()
    });
    let fits = uniform
        && soft.kind == Activation::Softmax
        && lnf.dim() == d
        && head.in_features() == d
        && head.out_features() == emb.vocab_size()
        && head.bias.data.iter().all(|&x| x == 0.0);
    fits.then_some(Gpt2Parts {
        emb,
        blocks,
        lnf,
        head,
    })
}
