use super::*;

#[test]
fn attention_rejects_bad_gqa() {
    // 5 query heads cannot evenly share 2 KV heads.
    let r = Attention::new(
        lin(8, 20, 1),
        lin(8, 8, 2),
        lin(8, 8, 3),
        lin(20, 8, 4),
        5,
        2,
        4,
        4,
        10000.0,
        RopeType::Norm,
    );
    assert!(r.is_err());
}

// ── FeedForward (SwiGLU) ──────────────────────────────────────────────────
#[test]
fn swiglu_matches_manual() {
    let (dim, ffn) = (4, 6);
    let ff = FeedForward::new(lin(dim, ffn, 1), lin(dim, ffn, 2), lin(ffn, dim, 3));
    let x = Tensor::matrix(1, dim, det(dim, 9)).unwrap();
    let got = ff.forward(&x).unwrap();

    let g = ff.gate.forward(&x).unwrap();
    let u = ff.up.forward(&x).unwrap();
    let h: Vec<f32> = (0..ffn)
        .map(|i| (g.data[i] / (1.0 + (-g.data[i]).exp())) * u.data[i])
        .collect();
    let want = ff
        .down
        .forward(&Tensor::matrix(1, ffn, h).unwrap())
        .unwrap();
    for (a, b) in got.data.iter().zip(&want.data) {
        assert!((a - b).abs() < 1e-6);
    }
    assert_eq!(got.shape, vec![1, dim]);
}

#[test]
fn block_cached_matches_full() {
    let (dim, seq) = (16, 5);
    let b = block(dim, 4, 2, 4, 32, 51);
    let x = Tensor::matrix(seq, dim, det(seq * dim, 61)).unwrap();
    let full = b.forward_full(&x).unwrap();
    let mut cache = KvLayer::default();
    for t in 0..seq {
        let inc = b
            .forward_one(&x.data[t * dim..(t + 1) * dim], t, &mut cache)
            .unwrap();
        for (d, &got) in inc.iter().enumerate() {
            assert!(
                (got - full.data[t * dim + d]).abs() < 1e-4,
                "block row {t} dim {d}"
            );
        }
    }
}

#[test]
fn model_cached_decode_matches_full_forward() {
    // End-to-end: feeding tokens one at a time (KV-cached) must reproduce the
    // last-row logits of the independent full forward at each step.
    let model = tiny_model();
    let tokens = [3usize, 7, 1, 9, 4, 0];
    let full = model.forward_tokens(&tokens).unwrap();
    let (_, vocab) = full.matrix_dims().unwrap();

    let mut cache = LlamaCache::new(model.blocks.len());
    for (t, &tok) in tokens.iter().enumerate() {
        let logits = model.forward_one(tok, &mut cache).unwrap();
        let row = &full.data[t * vocab..(t + 1) * vocab];
        for v in 0..vocab {
            let (got, want) = (logits[v], row[v]);
            assert!((got - want).abs() < 1e-3, "t{t} v{v}: {got} vs {want}");
        }
    }
    assert_eq!(cache.pos(), tokens.len());
}
