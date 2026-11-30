use super::*;

#[test]
fn transformer_block_accessors() {
    let block = minimal_block(8, 4, 16, 64);
    assert_eq!(block.context_len(), 8);
    assert_eq!(block.num_heads(), 4);
    assert_eq!(block.embedding_dim(), 16);
    assert_eq!(block.hidden_dim(), 64);
}

#[test]
fn transformer_block_name_contains_config() {
    let block = minimal_block(4, 2, 8, 32);
    let name = block.name();
    assert!(name.contains("heads=2") && name.contains("dim=8"));
}

#[test]
fn kv_cache_matches_full_forward() {
    // Token-at-a-time generation through the cache must reproduce the
    // full-sequence forward pass row for row.
    use crate::rng::Rng;
    let (t, heads, dim, hidden) = (6, 2, 8, 16);
    let mut rng = Rng::new(11);
    let mut randn = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.next_normal() * 0.2).collect() };
    let block = TransformerBlock::new(
        t,
        heads,
        dim,
        vec![1.0; dim],
        vec![0.0; dim],
        randn(dim * dim),
        randn(dim),
        randn(dim * dim),
        randn(dim),
        randn(dim * dim),
        randn(dim),
        randn(dim * dim),
        randn(dim),
        vec![1.0; dim],
        vec![0.0; dim],
        randn(dim * hidden),
        randn(hidden),
        randn(hidden * dim),
        randn(dim),
    )
    .unwrap();

    let x_data = randn(t * dim);
    let x = Tensor::matrix(t, dim, x_data.clone()).unwrap();
    let full = block.forward(&x).unwrap();

    let mut cache = KvCache::new(t, dim);
    for r in 0..t {
        let row = Tensor::matrix(1, dim, x_data[r * dim..(r + 1) * dim].to_vec()).unwrap();
        let inc = block.forward_with_cache(&row, &mut cache).unwrap();
        for d in 0..dim {
            let a = full.data[r * dim + d];
            let b = inc.data[d];
            assert!((a - b).abs() < 1e-4, "row {r} dim {d}: full={a} cached={b}");
        }
    }
    assert!(cache.is_full());
}
