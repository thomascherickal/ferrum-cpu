use super::*;

#[test]
fn qat_training_reduces_loss() {
    let mut rng = Rng::new(7);
    let mut net = TransformerNet::new(4, 4, 8, 2, 16, 1, &mut rng).unwrap();
    net.set_qat(true);
    assert!(net.qat_enabled());
    let tokens: Vec<usize> = (0..200).map(|i| i % 4).collect();
    let adam = Adam::new(0.01);
    let first = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    let mut last = first;
    for _ in 0..30 {
        last = train_transformer_epoch(&mut net, &tokens, 8, &adam, &mut rng).unwrap();
    }
    assert!(
        last < first * 0.5,
        "QAT loss did not halve: {first:.4} → {last:.4}"
    );
}

#[test]
fn qat_snaps_only_q8_0_eligible_matrices() {
    let mut rng = Rng::new(2);
    // embed 48: ne0 = 48 is not a multiple of 32, so those tensors stay f32;
    // hidden 64: ffn2 has ne0 = 64, so it is snapped.
    let mut net = TransformerNet::new(40, 8, 48, 2, 64, 1, &mut rng).unwrap();
    let before = net.snapshot_weights();
    net.fake_quantize_weights();
    let after = net.snapshot_weights();
    assert!(
        before.iter().zip(&after).any(|(a, b)| a != b),
        "ffn2 must be snapped"
    );
    let shapes: Vec<Vec<usize>> = net
        .param_tensors_mut()
        .iter()
        .map(|t| t.shape.clone())
        .collect();
    let mut changed_2d = 0;
    for ((sh, a), b) in shapes.iter().zip(&before).zip(&after) {
        if sh.len() == 1 {
            assert_eq!(a, b, "1-D params must never be snapped");
        } else if a != b {
            changed_2d += 1;
            assert_eq!(sh, &vec![64, 48], "only ffn2 [64,48] is eligible");
        }
    }
    assert_eq!(changed_2d, 1);
}

#[test]
fn qat_snap_is_idempotent_keeps_pos_emb_f32_and_tied_head_mirrors_embedding() {
    let mut rng = Rng::new(3);
    let mut net = TransformerNet::new(8, 4, 32, 2, 64, 1, &mut rng).unwrap();
    net.set_weight_tying(true);
    let pos_before = net.pos_emb.data.data.clone();
    net.fake_quantize_weights();
    // position_embd stays F32 in GGUF (llama-quantize convention): never snapped.
    assert_eq!(
        net.pos_emb.data.data, pos_before,
        "pos_emb must not be snapped"
    );
    let once = net.snapshot_weights();
    net.fake_quantize_weights();
    assert_eq!(net.snapshot_weights(), once, "snap must be idempotent");
    // head mirrors the snapped embedding
    let (v, e) = (8, 32);
    for i in 0..e {
        for j in 0..v {
            assert_eq!(
                net.head_w.data.data[i * v + j],
                net.tok_emb.data.data[j * e + i]
            );
        }
    }
}
