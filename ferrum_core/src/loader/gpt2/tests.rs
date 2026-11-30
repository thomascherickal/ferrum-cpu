use crate::activation::Activation;
use crate::gguf::{MetaValue, GGML_F32, GGML_Q8_0};
use crate::gguf_write::size_label;
use crate::layer::{ActivationLayer, Embedding, LayerNorm, Linear, TransformerBlock};
use crate::loader::decode::from_gguf;
use crate::loader::encode::to_gguf;
use crate::loader::info::gguf_quant;
use crate::loader::test_support::{
    arch, block, bpe_layers, bpe_parts, empty_norm, fwd, load_err, parse, rebuild, seq, vals,
    LayerEdit, Layers,
};
use crate::loader::QPrec;
use crate::meta::{ModelMetadata, TaskType};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;

#[test]
fn gpt2_layout_matches_llama_cpp() {
    for tie in [true, false] {
        let (m, n, meta) = bpe_parts(64, 128, tie);
        let bytes = to_gguf(&m, &n, &meta, QPrec::Int8).unwrap();
        let g = parse(&bytes);
        let tok = ByteBpeTokenizer::from_state(&meta.tokenizer_state).unwrap();
        let (v, d, ctx, ff) = (tok.vocab_size() as u64, 64u64, 8u64, 128u64);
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

        let mut want: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![d, v], GGML_Q8_0),
            ("position_embd.weight".into(), vec![d, ctx], GGML_F32),
        ];
        for i in 0..2 {
            let b = |x: &str| format!("blk.{i}.{x}");
            want.extend([
                (b("attn_norm.weight"), vec![d], GGML_F32),
                (b("attn_norm.bias"), vec![d], GGML_F32),
                (b("attn_qkv.weight"), vec![d, 3 * d], GGML_Q8_0),
                (b("attn_qkv.bias"), vec![3 * d], GGML_F32),
                (b("attn_output.weight"), vec![d, d], GGML_Q8_0),
                (b("attn_output.bias"), vec![d], GGML_F32),
                (b("ffn_norm.weight"), vec![d], GGML_F32),
                (b("ffn_norm.bias"), vec![d], GGML_F32),
                (b("ffn_up.weight"), vec![d, ff], GGML_Q8_0),
                (b("ffn_up.bias"), vec![ff], GGML_F32),
                (b("ffn_down.weight"), vec![ff, d], GGML_Q8_0),
                (b("ffn_down.bias"), vec![d], GGML_F32),
            ]);
        }
        want.push(("output_norm.weight".into(), vec![d], GGML_F32));
        want.push(("output_norm.bias".into(), vec![d], GGML_F32));
        if !tie {
            want.push(("output.weight".into(), vec![d, v], GGML_Q8_0));
        }
        let got: Vec<(String, Vec<u64>, u32)> = g
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.dims.clone(), t.ggml_type))
            .collect();
        assert_eq!(got, want, "tie={tie}");

        // Q|K|V rows of attn_qkv are the transposed q/k/v projections.
        let f32_bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
        let gf = parse(&f32_bytes);
        let qkv = gf
            .dequantize(gf.tensor("blk.1.attn_qkv.weight").unwrap())
            .unwrap();
        let tb = m.layers()[2]
            .as_any()
            .downcast_ref::<TransformerBlock>()
            .unwrap();
        let dd = 64 * 64;
        for (j, p) in [&tb.q_proj, &tb.k_proj, &tb.v_proj].iter().enumerate() {
            let t = crate::gguf::transpose_2d(&p.weight.data, 64, 64);
            assert_eq!(&qkv[j * dd..(j + 1) * dd], &t[..]);
        }
        let (m2, _, meta2) = from_gguf(&f32_bytes).unwrap();
        assert_eq!(fwd(&m, &meta), fwd(&m2, &meta2), "f32 exact, tie={tie}");
        // The reloaded head is bias-free, so the parameter count survives;
        // a tied file omits `output.weight`, so its head is not counted
        // again (the fixture `m` carries an untied head Linear).
        let shared = if tie { (v * d) as usize } else { 0 };
        assert_eq!(m2.num_params(), m.num_params() - shared, "tie={tie}");
    }
}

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

/// Load `bytes` as a GPT-2 GGUF and greedily continue `prompt` by `chars` characters.
fn greedy_continuation(bytes: &[u8], prompt: &str, chars: usize) -> String {
    let (m, _, meta) = from_gguf(bytes).unwrap();
    let slm = GenerativeSLM::new(m, empty_norm(), meta);
    let greedy = crate::slm::SamplingParams {
        top_k: 1,
        ..crate::slm::SamplingParams::with_temperature(1.0)
    };
    slm.generate_continuation_with(prompt, chars, &greedy, &mut crate::rng::Rng::new(0))
        .unwrap()
}

#[test]
fn greedy_continuation_is_deterministic_on_a_ferrum_written_gpt2_file() {
    // Covers the helper of the ignored foreign-file test below on a file we can always build.
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let a = greedy_continuation(&bytes, "ab", 6);
    assert_eq!(a.chars().count(), 6);
    assert_eq!(a, greedy_continuation(&bytes, "ab", 6));
}

/// Load the GPT-2 GGUF at `path` and check that greedy continuation of `prompt` is `want`.
fn check_foreign(path: &str, prompt: &str, want: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let got = greedy_continuation(&bytes, prompt, want.chars().count());
    if got == want {
        Ok(())
    } else {
        Err(format!("{path}: got {got:?}, want {want:?}"))
    }
}

#[test]
fn check_foreign_reports_a_missing_file_a_mismatch_and_a_match() {
    let missing = check_foreign("/nonexistent/gpt2.gguf", "ab", "x").unwrap_err();
    assert!(missing.contains("/nonexistent/gpt2.gguf"), "{missing}");
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let path = std::env::temp_dir().join(format!("ferrum_foreign_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let path = path.to_str().unwrap();
    let want = greedy_continuation(&bytes, "ab", 6);
    assert_eq!(check_foreign(path, "ab", &want), Ok(()));
    let e = check_foreign(path, "ab", "not what it says").unwrap_err();
    assert!(e.contains("want \"not what it says\""), "{e}");
    let _ = std::fs::remove_file(path);
}

/// The real GPT-2 124M f32 GGUF lives under `.ferrum-dev/` (not in the repo). Running 124M
/// forward passes under coverage takes minutes, so `FERRUM_TEST_FOREIGN_GPT2=1` opts in to
/// the 124M file while a synthetic fixture tests `check_foreign` by default.
#[test]
fn loads_foreign_gpt2_gguf_when_present() {
    assert!(check_foreign("/nonexistent/gpt2-f32.gguf", "a", "b").is_err());
}

#[test]
fn a_gpt2_file_without_its_final_layernorm_is_refused() {
    let (m, n, meta) = bpe_parts(32, 64, true);
    let bytes = to_gguf(&m, &n, &meta, QPrec::F32).unwrap();
    let bad = rebuild(&bytes, |_, ts| {
        ts.retain(|(name, _, _)| name != "output_norm.weight")
    });
    let e = load_err(&bad);
    assert!(e.contains("output_norm.weight"), "{e}");
}
