use super::*;

#[test]
/// The GGUF metadata keys llama.cpp reads for a gpt2 model, for a tied and an untied head.
fn gpt2_metadata_matches_llama_cpp() {
    for tie in [true, false] {
        let (m, n, meta) = bpe_parts(64, 128, tie);
        let bytes = to_gguf(&m, &n, &meta, QPrec::Int8).unwrap();
        let g = parse(&bytes);
        let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state).unwrap();
        let u = |k: &str| g.meta(k).cloned();
        let s = |x: &str| Some(MetaValue::String(x.into()));
        assert_eq!(u("general.architecture"), s("gpt2"));
        assert_eq!(u("general.name"), s("gguf test"));
        assert_eq!(
            u("general.size_label"),
            size_label(m.num_params() as u64).map(MetaValue::String)
        );
        assert_eq!(u("gpt2.context_length"), Some(MetaValue::U32(8)));
        assert_eq!(u("gpt2.embedding_length"), Some(MetaValue::U32(64)));
        assert_eq!(u("gpt2.block_count"), Some(MetaValue::U32(2)));
        assert_eq!(u("gpt2.feed_forward_length"), Some(MetaValue::U32(128)));
        assert_eq!(u("gpt2.attention.head_count"), Some(MetaValue::U32(4)));
        assert_eq!(
            u("gpt2.attention.layer_norm_epsilon"),
            Some(MetaValue::F32(1e-5))
        );
        assert_eq!(u("tokenizer.ggml.model"), s("gpt2"));
        assert_eq!(u("tokenizer.ggml.pre"), s("gpt-2"));
        let strs = |x: Vec<String>| {
            Some(MetaValue::Array(
                x.into_iter().map(MetaValue::String).collect(),
            ))
        };
        assert_eq!(u("tokenizer.ggml.tokens"), strs(tok.gguf_tokens()));
        assert_eq!(u("tokenizer.ggml.merges"), strs(tok.gguf_merges()));
        assert_eq!(
            u("tokenizer.ggml.token_type"),
            Some(crate::gguf::NumArray::I32(tok.gguf_token_types()).into_meta())
        );
        let eos = tok.eos_id().unwrap() as u32;
        assert_eq!(u("tokenizer.ggml.bos_token_id"), Some(MetaValue::U32(eos)));
        assert_eq!(u("tokenizer.ggml.eos_token_id"), Some(MetaValue::U32(eos)));
        assert_eq!(
            u("tokenizer.ggml.add_bos_token"),
            Some(MetaValue::Bool(false))
        );
        assert_eq!(
            u("tokenizer.ggml.add_eos_token"),
            Some(MetaValue::Bool(false))
        );
        assert_eq!(u("general.file_type"), Some(MetaValue::U32(7)));
        assert_eq!(u("general.quantization_version"), Some(MetaValue::U32(2)));
        assert_eq!(u("ferrum.format"), Some(MetaValue::U32(1)));
        assert_eq!(u("ferrum.quant"), s("int8"));
        assert_eq!(u("ferrum.normalizer"), s(""));
        let mut no_tok = meta.clone();
        no_tok.tokenizer_state.clear();
        assert_eq!(u("ferrum.metadata"), s(&no_tok.to_json()));
    }
}
