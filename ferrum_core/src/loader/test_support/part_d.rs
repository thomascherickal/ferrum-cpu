use super::*;

pub(in super::super) fn fwd(m: &Sequential, meta: &ModelMetadata) -> Vec<f32> {
    m.forward(&ids_input(meta.input_dim, meta.output_dim))
        .unwrap()
        .data
}

pub(in super::super) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// A compact GPT-2-codec config with multiple of 32 dims, trained briefly.
pub(in super::super) fn trained_slm(qat: bool) -> GenerativeSLM {
    let cfg = TransformerConfig {
        context_len: 16,
        embed_dim: 32,
        num_heads: 4,
        num_blocks: 1,
        hidden_dim: 64,
        vocab_size: 270,
        weight_tying: true,
        max_tokens: 16 * 8,
        qat,
        ..TransformerConfig::default()
    };
    GenerativeSLM::train_transformer_config(
        &gguf_corpus()[..800],
        &cfg,
        &mut crate::rng::Rng::new(1),
        |_, _| {},
    )
    .unwrap()
}

pub(in super::super) fn parse(bytes: &[u8]) -> Gguf {
    Gguf::parse(bytes.to_vec()).unwrap()
}

pub(in super::super) fn arch(bytes: &[u8]) -> String {
    parse(bytes).architecture().unwrap().to_string()
}

pub(in super::super) type Tensors = Vec<(String, Vec<u64>, Vec<f32>)>;

pub(in super::super) type Kv = std::collections::BTreeMap<String, MetaValue>;

pub(in super::super) type GgufEdit = Box<dyn Fn(&mut Kv, &mut Tensors)>;

pub(in super::super) type LayerEdit = Box<dyn Fn(&mut Layers)>;

/// Re-emit an F32-only GGUF after editing its metadata and tensors.
pub(in super::super) fn rebuild(bytes: &[u8], edit: impl FnOnce(&mut Kv, &mut Tensors)) -> Vec<u8> {
    let g = parse(bytes);
    let mut meta = g.metadata.clone();
    let mut ts: Tensors = g
        .tensors
        .iter()
        .map(|t| (t.name.clone(), t.dims.clone(), g.dequantize(t).unwrap()))
        .collect();
    edit(&mut meta, &mut ts);
    let mut b = GgufBuilder::new();
    for (k, v) in meta {
        b.meta(&k, v);
    }
    for (n, d, v) in ts {
        b.tensor(&n, &d, GGML_F32, encode_tensor(&v, GGML_F32).unwrap());
    }
    b.into_bytes()
}

pub(in super::super) fn load_err(bytes: &[u8]) -> String {
    from_gguf(bytes)
        .err()
        .expect("expected an error")
        .to_string()
}

pub(in super::super) const FINF_HINT: &str =
    "old Ferrum .bin (FINF) model — this format was removed; retrain to produce a .gguf";

pub(in super::super) fn load_err_of<T>(r: Result<T>) -> String {
    r.err().expect("expected error").to_string()
}
