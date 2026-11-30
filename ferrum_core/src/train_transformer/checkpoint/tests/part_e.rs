use super::*;

#[test]
fn checkpoint_rejects_inconsistent_headers_and_tensors() {
    use crate::gguf::MetaValue;
    let (net, rng) = trained_net(true, true);
    let bytes = net.save_checkpoint(&rng);
    let key = |k: &str| format!("ferrum.ckpt.{k}");
    // A missing or mistyped scalar names its key.
    for k in [
        "vocab", "context", "embed", "heads", "hidden", "blocks", "step", "rng",
    ] {
        let kk = key(k);
        let b = crate::ckpt::rewrite(&bytes, |m| drop(m.remove(&kk)), None);
        let e = TransformerNet::load_checkpoint(&b)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(&kk), "{k}: {e}");
    }
    for k in ["qat", "tie"] {
        let kk = key(k);
        let b = crate::ckpt::rewrite(&bytes, |m| drop(m.remove(&kk)), None);
        assert!(TransformerNet::load_checkpoint(&b).is_err(), "{k}");
        let b = crate::ckpt::rewrite(
            &bytes,
            |m| {
                m.insert(kk.clone(), MetaValue::U32(1));
            },
            None,
        );
        assert!(TransformerNet::load_checkpoint(&b).is_err(), "{k} type");
    }
    // Header says a different shape than the tensors hold.
    let b = crate::ckpt::rewrite(
        &bytes,
        |m| {
            m.insert(key("embed"), MetaValue::U32(16));
        },
        None,
    );
    let e = TransformerNet::load_checkpoint(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("does not match its tensors"), "{e}");
    // Invalid architecture numbers are rejected by the constructor.
    for (k, v) in [("vocab", 0), ("heads", 3)] {
        let b = crate::ckpt::rewrite(
            &bytes,
            |m| {
                m.insert(key(k), MetaValue::U32(v));
            },
            None,
        );
        assert!(TransformerNet::load_checkpoint(&b).is_err(), "{k}");
    }
    // A dropped moment tensor is an error (the directory no longer matches
    // the header), never zero-filled.
    let b = crate::ckpt::rewrite(&bytes, |_| {}, Some("p3.v"));
    let e = TransformerNet::load_checkpoint(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("does not match its tensors"), "{e}");
}
