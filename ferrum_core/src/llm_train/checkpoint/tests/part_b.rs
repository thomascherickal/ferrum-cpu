use super::*;

#[test]
fn checkpoint_rejects_wrong_architecture_truncation_and_tampering() {
    use crate::gguf::MetaValue;
    let (t, rng) = trained_trainer(true);
    let bytes = t.save_checkpoint(&rng);
    let mut fresh = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
    for cut in [0, 4, 100, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            fresh.load_checkpoint_into(&bytes[..cut]).is_err(),
            "cut {cut}"
        );
    }
    // A TransformerNet checkpoint is not a Llama checkpoint.
    let mut r = Rng::new(1);
    let net = crate::train_transformer::TransformerNet::new(6, 4, 8, 2, 16, 1, &mut r).unwrap();
    let e = fresh
        .load_checkpoint_into(&net.save_checkpoint(&r))
        .err()
        .unwrap();
    assert!(
        e.to_string().contains("not a ferrum-llama-checkpoint"),
        "{e}"
    );
    let key = |k: &str| format!("ferrum.ckpt.{k}");
    for k in [
        "vocab",
        "model_dim",
        "layers",
        "heads",
        "kv_heads",
        "head_dim",
        "ffn",
        "step",
        "rng",
        "qat",
    ] {
        let kk = key(k);
        let b = crate::ckpt::rewrite(&bytes, |m| drop(m.remove(&kk)), None);
        let e = fresh.load_checkpoint_into(&b).err().unwrap().to_string();
        assert!(e.contains(&kk), "{k}: {e}");
    }
    // Every shape key is cross-checked against the model it loads into.
    for k in [
        "vocab",
        "model_dim",
        "layers",
        "heads",
        "kv_heads",
        "head_dim",
        "ffn",
    ] {
        for v in [99, 4_000_000_000] {
            let b = crate::ckpt::rewrite(
                &bytes,
                |m| {
                    m.insert(key(k), MetaValue::U32(v));
                },
                None,
            );
            let e = fresh.load_checkpoint_into(&b).err().unwrap().to_string();
            assert!(e.contains("does not match this model"), "{k}={v}: {e}");
        }
    }
    // Tensors that disagree with the model's parameter sizes.
    let b = crate::ckpt::rewrite(&bytes, |_| {}, Some("p2.m"));
    let e = fresh.load_checkpoint_into(&b).err().unwrap().to_string();
    assert!(e.contains("missing tensor 'p2.m'"), "{e}");
    // A failed load leaves the target trainer untouched: weights and Adam
    // moments are bit-identical, even when the failure is the *last* tensor
    // (so earlier ones were already read successfully).
    let bits = |t: &LlamaTrainer| {
        [t.model_flat(), t.m.to_flat(), t.v.to_flat()]
            .map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    let before = bits(&fresh);
    let last = param_data_ref(&fresh.model).len() - 1;
    let b = crate::ckpt::rewrite(&bytes, |_| {}, Some(&format!("p{last}.v")));
    assert!(fresh.load_checkpoint_into(&b).is_err());
    assert_eq!(bits(&fresh), before);
    assert_eq!(fresh.step_count(), 0);
    assert!(!fresh.qat_enabled());
}
