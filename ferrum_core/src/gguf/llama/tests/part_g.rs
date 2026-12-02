//! Unit tests of the named loader steps in `dims.rs` and `block.rs`.
use super::*;

#[test]
fn llama_dims_reads_synth_metadata_and_defaults() {
    let g = Gguf::parse(synth_llama()).unwrap();
    let (arch, d) = g.llama_dims().unwrap();
    assert_eq!(arch, "llama");
    assert_eq!((d.dim, d.n_layers, d.n_heads, d.ffn), (8, 2, 2, 16));
    // head_dim, n_kv and rope_dim follow from the head count and width.
    assert_eq!((d.head_dim, d.n_kv, d.rope_dim, d.ctx), (4, 2, 4, 32));
    assert_eq!(d.rope_type, RopeType::Norm);
    let cfg = d.config(10);
    assert_eq!((cfg.vocab_size, cfg.model_dim, cfg.n_kv_heads), (10, 8, 2));
    assert_eq!(cfg.norm_eps, d.eps);
}

#[test]
fn attn_widths_multiply_and_refuse_overflow() {
    let g = Gguf::parse(synth_llama()).unwrap();
    let (_, mut d) = g.llama_dims().unwrap();
    assert_eq!(d.attn_widths().unwrap(), (8, 8));
    d.n_kv = usize::MAX;
    let err = d.attn_widths().unwrap_err().to_string();
    assert!(err.contains("GGUF attention dims overflow"), "{err}");
}

#[test]
fn llama_block_and_rms_norm_load_one_layer() {
    let g = Gguf::parse(synth_llama()).unwrap();
    let (_, d) = g.llama_dims().unwrap();
    assert!(g.llama_block(1, &d, d.attn_widths().unwrap(), None).is_ok());
    assert!(g.rms_norm("output_norm.weight", 8, d.eps).is_ok());
    let err = g.rms_norm("output_norm.weight", 7, d.eps).unwrap_err();
    assert!(err.to_string().contains("length is not 7"), "{err}");
}
