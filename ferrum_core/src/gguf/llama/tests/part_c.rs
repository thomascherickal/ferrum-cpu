use super::*;

#[test]
fn rope_scaling_metadata_sets_the_linear_factor_as_llama_cpp_reads_it() {
    use crate::llm::RopeScaling;
    let lin = |kv: &[(&str, MetaValue)]| {
        let m = with_rope_meta(kv).load_llama_prec(None).unwrap();
        assert!(m.cfg.rope_scaling.freq_factors.is_empty());
        m.cfg.rope_scaling.linear_factor
    };
    let (s, f) = (MetaValue::String, MetaValue::F32);
    // No scaling metadata: unscaled.
    let plain = with_rope_meta(&[]).load_llama_prec(None).unwrap();
    assert_eq!(plain.cfg.rope_scaling, RopeScaling::default());
    assert_eq!(
        lin(&[
            ("scaling.type", s("linear".into())),
            ("scaling.factor", f(4.0))
        ]),
        4.0
    );
    // A factor without a type is linear (llama.cpp's default type); the legacy key too.
    assert_eq!(lin(&[("scaling.factor", f(4.0))]), 4.0);
    assert_eq!(lin(&[("scale_linear", f(2.0))]), 2.0);
    // Factor 0 means none; "none" alone or with factor 1 is unscaled; attn_factor 1 is fine.
    assert_eq!(lin(&[("scaling.factor", f(0.0))]), 1.0);
    assert_eq!(lin(&[("scaling.type", s("none".into()))]), 1.0);
    assert_eq!(
        lin(&[
            ("scaling.type", s("none".into())),
            ("scaling.factor", f(1.0))
        ]),
        1.0
    );
    assert_eq!(lin(&[("scaling.attn_factor", f(1.0))]), 1.0);
    // And the scaling reaches the forward pass.
    let scaled = with_rope_meta(&[("scaling.factor", f(4.0))])
        .load_llama_prec(None)
        .unwrap();
    let toks = [1usize, 4, 2, 7, 0];
    assert_ne!(
        plain.forward_tokens(&toks).unwrap().data,
        scaled.forward_tokens(&toks).unwrap().data
    );
}

#[test]
fn unsupported_rope_scaling_is_refused_never_run_unscaled() {
    let (s, f) = (MetaValue::String, MetaValue::F32);
    for ty in ["yarn", "longrope", "llama3", "dynamic"] {
        let g = with_rope_meta(&[("scaling.type", s(ty.into())), ("scaling.factor", f(4.0))]);
        llama_err(&g, &format!("RoPE scaling type '{ty}' is not supported"));
    }
    llama_err(
        &with_rope_meta(&[("scaling.type", MetaValue::U32(1))]),
        "'llama.rope.scaling.type' is not a string",
    );
    llama_err(
        &with_rope_meta(&[
            ("scaling.type", s("none".into())),
            ("scaling.factor", f(2.0)),
        ]),
        "is \"none\" but the scaling factor is 2",
    );
    llama_err(
        &with_rope_meta(&[("scaling.attn_factor", f(0.5))]),
        "attn_factor 0.5 is not supported",
    );
    llama_err(
        &with_rope_meta(&[("scaling.factor", f(-2.0))]),
        "finite and > 0",
    );
}

#[test]
fn rope_freqs_of_the_wrong_length_is_refused() {
    // rope_dim 4 needs 2 factors. The check fires on the directory entry, before any data.
    let mut g = Gguf::parse(synth_llama()).unwrap();
    g.tensors.push(crate::gguf::TensorInfo {
        name: "rope_freqs.weight".into(),
        dims: vec![3],
        ggml_type: GGML_F32,
        offset: 0,
    });
    llama_err(&g, "rope_freqs.weight has dims [3], expected [2]");
}
