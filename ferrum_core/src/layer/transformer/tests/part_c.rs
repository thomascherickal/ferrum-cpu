use super::*;

#[test]
fn block_ffn_uses_gelu_in_full_and_cached_paths() {
    // Attention contributes nothing (all zero weights), so out = x + ffn2(gelu(ffn1(ln2(x)))).
    // A negative pre-activation distinguishes GELU (-0.154 at -0.5) from ReLU (0).
    let z = |n: usize| vec![0.0f32; n];
    let block = TransformerBlock::new(
        1,
        1,
        2,
        vec![1.0; 2],
        z(2),
        z(4),
        z(2),
        z(4),
        z(2),
        z(4),
        z(2),
        z(4),
        z(2),
        vec![1.0; 2],
        z(2),
        vec![-0.5, 0.0],
        z(1), // ffn1: hidden = -0.5 * norm2[0]
        vec![1.0, 0.0],
        z(2), // ffn2: out[0] += hidden
    )
    .unwrap();
    let x = Tensor::matrix(1, 2, vec![3.0, 1.0]).unwrap();
    let n2 = block.ln2.forward(&x).unwrap();
    assert!(n2.data[0] > 0.9, "norm2[0] = {}", n2.data[0]);
    let pre = -0.5 * n2.data[0];
    let want = [3.0 + crate::activation::gelu(pre), 1.0];
    assert!(
        crate::activation::gelu(pre) < -0.1,
        "test must hit the negative lobe"
    );
    let full = block.forward(&x).unwrap();
    let mut cache = KvCache::new(1, 2);
    let cached = block.forward_with_cache(&x, &mut cache).unwrap();
    for (d, &w) in want.iter().enumerate() {
        let got = full.data[d];
        assert!((got - w).abs() < 1e-6, "full[{d}] {got} vs {w}");
        assert!((cached.data[d] - w).abs() < 1e-6, "cached[{d}]");
    }
}

#[test]
fn kv_cache_overflow_errors() {
    let block = minimal_block(2, 1, 4, 8);
    let mut cache = KvCache::new(2, 4);
    let row = Tensor::matrix(1, 4, vec![0.1; 4]).unwrap();
    block.forward_with_cache(&row, &mut cache).unwrap();
    block.forward_with_cache(&row, &mut cache).unwrap();
    assert!(block.forward_with_cache(&row, &mut cache).is_err());
    cache.clear();
    assert!(block.forward_with_cache(&row, &mut cache).is_ok());
}

#[test]
fn transformer_block_invalid_heads_rejected() {
    // 3 heads do not divide dim=8; 0 heads is invalid; 0 context invalid.
    let c = 8usize;
    let mk = |ctx: usize, heads: usize| {
        TransformerBlock::new(
            ctx,
            heads,
            c,
            vec![1.0; c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
            vec![1.0; c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
            vec![0.0; c * c],
            vec![0.0; c],
        )
    };
    assert!(mk(4, 3).is_err());
    assert!(mk(4, 0).is_err());
    assert!(mk(0, 2).is_err());
    assert!(mk(4, 2).is_ok());
}
