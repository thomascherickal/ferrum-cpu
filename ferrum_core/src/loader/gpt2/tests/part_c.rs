use super::*;

#[test]
fn gpt2_codec_needs_the_exact_bpe_slm_shape() {
    let arch_of = |layers: Layers, meta: &ModelMetadata| {
        arch(&to_gguf(&seq(layers), &empty_norm(), meta, QPrec::F32).unwrap())
    };
    let (_, meta) = bpe_layers(32, 64, true);
    let v = meta.output_dim;
    let base = || bpe_layers(32, 64, true).0;
    assert_eq!(arch_of(base(), &meta), "gpt2");

    let mut cls = meta.clone();
    cls.task = TaskType::Classification;
    assert_eq!(arch_of(base(), &cls), "ferrum", "not an SLM");
    let mut chars = meta.clone();
    chars.tokenizer_state.clear();
    assert_eq!(arch_of(base(), &chars), "ferrum", "char-level");

    let ln = || -> Box<dyn crate::layer::Layer> {
        Box::new(LayerNorm::new(32, vals(32, 1), vals(32, 2)).unwrap())
    };
    let variants: Vec<(&str, LayerEdit)> = vec![
        (
            "too few layers",
            Box::new(|l: &mut Layers| {
                l.remove(1);
                l.remove(1);
            }),
        ),
        (
            "first is not Embedding",
            Box::new(move |l: &mut Layers| l[0] = ln()),
        ),
        (
            "middle is not a block",
            Box::new(move |l: &mut Layers| l[2] = ln()),
        ),
        (
            "no final LayerNorm",
            Box::new(|l: &mut Layers| l[3] = block(8, 32, 64, 50)),
        ),
        (
            "head is not Linear",
            Box::new(move |l: &mut Layers| l[4] = ln()),
        ),
        (
            "last is not an activation",
            Box::new(move |l: &mut Layers| l[5] = ln()),
        ),
        (
            "last is not Softmax",
            Box::new(|l: &mut Layers| l[5] = Box::new(ActivationLayer::new(Activation::ReLU))),
        ),
        (
            "head has a bias",
            Box::new(move |l: &mut Layers| {
                l[4] = Box::new(Linear::new(32, v, vals(32 * v, 7), vals(v, 8)).unwrap())
            }),
        ),
        (
            "head width is not the vocab",
            Box::new(move |l: &mut Layers| {
                l[4] = Box::new(Linear::new(32, 3, vals(96, 7), vec![0.0; 3]).unwrap())
            }),
        ),
        (
            "blocks differ",
            Box::new(|l: &mut Layers| l[2] = block(8, 32, 96, 50)),
        ),
        (
            "block context differs",
            Box::new(|l: &mut Layers| {
                l[2] = Box::new(
                    TransformerBlock::from_parts(
                        4,
                        4,
                        32,
                        LayerNorm::new(32, vals(32, 1), vals(32, 2)).unwrap(),
                        Linear::new(32, 32, vals(1024, 3), vals(32, 4)).unwrap(),
                        Linear::new(32, 32, vals(1024, 5), vals(32, 6)).unwrap(),
                        Linear::new(32, 32, vals(1024, 7), vals(32, 8)).unwrap(),
                        Linear::new(32, 32, vals(1024, 9), vals(32, 10)).unwrap(),
                        LayerNorm::new(32, vals(32, 11), vals(32, 12)).unwrap(),
                        Linear::new(32, 64, vals(2048, 13), vals(64, 14)).unwrap(),
                        Linear::new(64, 32, vals(2048, 15), vals(32, 16)).unwrap(),
                    )
                    .unwrap(),
                )
            }),
        ),
    ];
    for (why, edit) in variants {
        let mut l = base();
        edit(&mut l);
        let bytes = to_gguf(&seq(l), &empty_norm(), &meta, QPrec::F32).unwrap();
        assert_eq!(arch(&bytes), "ferrum", "{why}");
        from_gguf(&bytes).expect(why);
    }
}
