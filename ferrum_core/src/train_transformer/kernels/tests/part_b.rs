use super::*;

#[test]
fn attn_fwd_is_causal_and_its_probs_are_row_softmaxes() {
    let (q, k, v) = (mat(M, C, 0.1), mat(M, C, 0.4), mat(M, C, 0.9));
    let (out, probs) = attn_fwd(&q, &k, &v, BATCH, T, HEADS).unwrap();
    assert_eq!(probs.len(), BATCH * HEADS * T * T);
    for (n, row) in probs.chunks(T).enumerate() {
        let i = n % T; // query position within its T x T block
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            row[i + 1..].iter().all(|&p| p == 0.0),
            "future key has weight"
        );
    }
    // Position 0 of each sequence sees only itself: its output is its own V row.
    for b in 0..BATCH {
        let r = b * T * C;
        assert_eq!(out.data[r..r + C], v.data[r..r + C]);
    }
    // Changing the last position's K and V leaves every earlier output unchanged.
    let (mut k2, mut v2) = (k.clone(), v.clone());
    for c in 0..C {
        k2.data[(T - 1) * C + c] += 3.0;
        v2.data[(T - 1) * C + c] -= 2.0;
    }
    let (out2, _) = attn_fwd(&q, &k2, &v2, BATCH, T, HEADS).unwrap();
    assert_eq!(out.data[..(T - 1) * C], out2.data[..(T - 1) * C]);
    assert_ne!(out.data[(T - 1) * C..T * C], out2.data[(T - 1) * C..T * C]);
}

#[test]
fn attn_bwd_matches_finite_differences() {
    let (q, k, v) = (mat(M, C, 0.1), mat(M, C, 0.4), mat(M, C, 0.9));
    let r = data(M * C, 1.7);
    let (_, probs) = attn_fwd(&q, &k, &v, BATCH, T, HEADS).unwrap();
    let d_out = Tensor::matrix(M, C, r.clone()).unwrap();
    let (dq, dk, dv) = attn_bwd(&d_out, &q, &k, &v, &probs, BATCH, T, HEADS).unwrap();
    let t = |v: &[f32]| Tensor::matrix(M, C, v.to_vec()).unwrap();
    let loss = |q: &Tensor, k: &Tensor, v: &Tensor| {
        dot(&attn_fwd(q, k, v, BATCH, T, HEADS).unwrap().0.data, &r)
    };
    assert_fd("dq", &q.data, &dq.data, |x| loss(&t(x), &k, &v));
    assert_fd("dk", &k.data, &dk.data, |x| loss(&q, &t(x), &v));
    assert_fd("dv", &v.data, &dv.data, |x| loss(&q, &k, &t(x)));
}
