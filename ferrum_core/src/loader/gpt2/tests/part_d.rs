use super::*;

#[test]
fn gpt2_without_eos_is_refused() {
    // A tokenizer with merges but no special tokens.
    let (layers, mut meta) = bpe_layers(32, 64, true);
    let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state).unwrap();
    let plain = tok.encode_state().split('\n').next().unwrap().to_string();
    let plain_tok = ByteBpeTokenizer::from_state(&plain).unwrap();
    assert_eq!(plain_tok.eos_id(), None);
    // Model vocab must match: drop the trailing special rows.
    let v = plain_tok.vocab_size();
    let emb = layers[0].as_any().downcast_ref::<Embedding>().unwrap();
    let d = 32;
    let token = emb.token_weight.data[..v * d].to_vec();
    let mut l = layers;
    l[0] = Box::new(Embedding::new(v, 8, d, token.clone(), vals(8 * d, 2)).unwrap());
    l[4] =
        Box::new(Linear::new(d, v, crate::gguf::transpose_2d(&token, v, d), vec![0.0; v]).unwrap());
    meta.tokenizer_state = plain;
    meta.output_dim = v;
    let model = seq(l);
    let err = to_gguf(&model, &empty_norm(), &meta, QPrec::F32).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("<|endoftext|>") && msg.contains("token 11"),
        "{msg}"
    );
}

#[test]
fn foreign_vocab_order_is_remapped_onto_ferrum_ids() {
    // Simulate a foreign GPT-2 file: same tokens, but the 256 byte tokens
    // rotated by one (a permutation that is not its own inverse). The loader must map them
    // back and permute the embedding rows to match.
    let (m, n, meta) = bpe_parts(32, 64, false);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let d = 32;
    let foreign = rebuild(&bytes, |kv, ts| {
        if let Some(MetaValue::Array(tokens)) = kv.get_mut("tokenizer.ggml.tokens") {
            tokens[..256].rotate_left(1);
        }
        for (name, _, data) in ts.iter_mut() {
            if name == "token_embd.weight" || name == "output.weight" {
                let mut rows: Vec<Vec<f32>> = data.chunks(d).map(|r| r.to_vec()).collect();
                rows[..256].rotate_left(1);
                *data = rows.concat();
            }
        }
        kv.remove("ferrum.metadata");
        kv.remove("ferrum.normalizer");
        kv.remove("general.name");
    });
    let (m2, n2, meta2) = from_gguf(&foreign).unwrap();
    assert_eq!(fwd(&m, &meta), fwd(&m2, &meta2));
    assert_eq!(meta2.tokenizer_state, meta.tokenizer_state);
    // Without ferrum.metadata the metadata is rebuilt from gpt2.* keys.
    assert_eq!(meta2.task, TaskType::TransformerSLM);
    assert_eq!(meta2.input_dim, 8);
    assert_eq!(meta2.output_dim, meta.output_dim);
    assert_eq!(meta2.dataset_name, "gpt2");
    assert_eq!(meta2.feature_names.len(), 8);
    assert_eq!(n2.encode(), "");
    // ...and gguf_quant falls back to general.file_type.
    assert_eq!(gguf_quant(&foreign).unwrap(), "f32");
}

/// Round 3, finding 2: a foreign gpt2 file with `embedding_length = 0`,
/// a 2^40 context and zero-size `[0, n]` tensors used to load and then
/// allocate feature names / ranges by the context (TBs from ~2 KB). Such
/// tensors are illegal now (only 1-D `[0]` may be empty), so it fails at
/// parse, fast.
#[test]
fn zero_width_gpt2_with_huge_context_fails_fast() {
    let (m, n, meta) = bpe_parts(32, 64, true);
    let gpt2 = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let v = parse(&gpt2).tensor("token_embd.weight").unwrap().dims[1];
    let bad = rebuild(&gpt2, |kv, ts| {
        kv.insert("gpt2.embedding_length".into(), MetaValue::U32(0));
        kv.insert("gpt2.block_count".into(), MetaValue::U32(0));
        kv.insert("gpt2.context_length".into(), MetaValue::U64(1 << 40));
        kv.remove("ferrum.metadata");
        *ts = vec![
            ("token_embd.weight".into(), vec![0, v], vec![]),
            ("position_embd.weight".into(), vec![0, 1 << 40], vec![]),
            ("output_norm.weight".into(), vec![0], vec![]),
            ("output_norm.bias".into(), vec![0], vec![]),
        ];
    });
    let t = std::time::Instant::now();
    let e = load_err(&bad);
    assert!(e.contains("only a 1-D [0]"), "{e}");
    assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
}
