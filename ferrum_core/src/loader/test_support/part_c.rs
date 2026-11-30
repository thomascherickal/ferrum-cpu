use super::*;

pub(in super::super) fn slm_meta(
    ctx: usize,
    vocab: usize,
    tokenizer_state: String,
) -> ModelMetadata {
    ModelMetadata {
        dataset_name: "gguf test".into(),
        task: TaskType::TransformerSLM,
        feature_names: (0..ctx).map(|i| format!("c_{i}")).collect(),
        feature_ranges: vec![[0.0, vocab as f32]; ctx],
        class_names: vec![],
        target_name: "next_char".into(),
        target_range: [0.0, vocab as f32],
        input_dim: ctx,
        output_dim: vocab,
        tokenizer_state,
    }
}

pub(in super::super) type Layers = Vec<Box<dyn crate::layer::Layer>>;

pub(in super::super) fn block(
    ctx: usize,
    d: usize,
    h: usize,
    s: usize,
) -> Box<dyn crate::layer::Layer> {
    Box::new(
        TransformerBlock::new(
            ctx,
            4,
            d,
            vals(d, s),
            vals(d, s + 1),
            vals(d * d, s + 2),
            vals(d, s + 3),
            vals(d * d, s + 4),
            vals(d, s + 5),
            vals(d * d, s + 6),
            vals(d, s + 7),
            vals(d * d, s + 8),
            vals(d, s + 9),
            vals(d, s + 10),
            vals(d, s + 11),
            vals(d * h, s + 12),
            vals(h, s + 13),
            vals(h * d, s + 14),
            vals(d, s + 15),
        )
        .unwrap(),
    )
}

pub(in super::super) fn seq(layers: Layers) -> Sequential {
    layers.into_iter().fold(Sequential::new(), |m, l| m.with(l))
}

/// The layers of a GPT-2-codec model built directly (fast, every parameter
/// distinct): `Embedding, TransformerBlock×2, LayerNorm, Linear, Softmax`,
/// plus its BPE metadata.
pub(in super::super) fn bpe_layers(
    embed: usize,
    hidden: usize,
    tie: bool,
) -> (Layers, ModelMetadata) {
    let tok = ByteBpeTokenizer::train(&gguf_corpus(), 300).unwrap();
    let (v, ctx, d, h) = (tok.vocab_size(), 8, embed, hidden);
    let token = vals(v * d, 1);
    let head = if tie {
        crate::gguf::transpose_2d(&token, v, d)
    } else {
        vals(d * v, 92)
    };
    let layers: Layers = vec![
        Box::new(Embedding::new(v, ctx, d, token, vals(ctx * d, 2)).unwrap()),
        block(ctx, d, h, 10),
        block(ctx, d, h, 30),
        Box::new(LayerNorm::new(d, vals(d, 90), vals(d, 91)).unwrap()),
        Box::new(Linear::without_bias(d, v, head).unwrap()),
        Box::new(ActivationLayer::new(Activation::Softmax)),
    ];
    (layers, slm_meta(ctx, v, tok.encode_state()))
}

pub(in super::super) fn empty_norm() -> Normalizer {
    Normalizer {
        means: vec![],
        stds: vec![],
    }
}
