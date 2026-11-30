use super::*;

#[test]
fn tokenizer_file_rejects_truncation_wrong_architecture_and_bad_state() {
    use crate::gguf::MetaValue;
    let b = trained_tok().to_gguf_bytes();
    assert!(ByteBpeTokenizer::from_gguf_bytes(&b[..b.len() / 2]).is_err());
    assert!(ByteBpeTokenizer::from_gguf_bytes(b"GGUF").is_err());
    let set = |k: &str, v: MetaValue| {
        let k = k.to_string();
        crate::ckpt::rewrite(
            &b,
            move |m| {
                m.insert(k, v);
            },
            None,
        )
    };
    let e = ByteBpeTokenizer::from_gguf_bytes(&set(
        "general.architecture",
        MetaValue::String("gpt2".into()),
    ))
    .err()
    .unwrap();
    assert!(e.to_string().contains("not a ferrum-tokenizer"), "{e}");
    let mut no_arch = b.clone();
    no_arch = crate::ckpt::rewrite(&no_arch, |m| drop(m.remove("general.architecture")), None);
    assert!(ByteBpeTokenizer::from_gguf_bytes(&no_arch).is_err());
    // A state string that does not parse.
    let e = ByteBpeTokenizer::from_gguf_bytes(&set(
        "tokenizer.ferrum.state",
        MetaValue::String("not-a-pair".into()),
    ));
    assert!(e.is_err());
    // A state that disagrees with the arrays (different merge count).
    let other = ByteBpeTokenizer::train("abab abab abab", 270)
        .unwrap()
        .encode_state();
    let e =
        ByteBpeTokenizer::from_gguf_bytes(&set("tokenizer.ferrum.state", MetaValue::String(other)))
            .err()
            .unwrap();
    assert!(e.to_string().contains("disagree"), "{e}");
    // Arrays edited while the state is intact.
    for key in ["tokens", "merges", "token_type"] {
        let key = format!("tokenizer.ggml.{key}");
        let bad = crate::ckpt::rewrite(
            &b,
            |m| {
                if let Some(MetaValue::Array(a)) = m.get_mut(&key) {
                    a.pop();
                } else if let Some(MetaValue::Nums(crate::gguf::NumArray::I32(a))) = m.get_mut(&key)
                {
                    a.pop();
                }
            },
            None,
        );
        let e = ByteBpeTokenizer::from_gguf_bytes(&bad).err().unwrap();
        assert!(e.to_string().contains("disagree"), "{key}: {e}");
    }
    // An empty token_type array is accepted by the reader, then the state disagrees.
    let empty = crate::ckpt::rewrite(
        &b,
        |m| {
            m.insert("tokenizer.ggml.token_type".into(), MetaValue::Array(vec![]));
        },
        None,
    );
    let e = ByteBpeTokenizer::from_gguf_bytes(&empty).err().unwrap();
    assert!(e.to_string().contains("disagree"), "{e}");
    // Arrays removed or mistyped.
    for key in ["tokens", "merges", "token_type"] {
        let key = format!("tokenizer.ggml.{key}");
        let gone = crate::ckpt::rewrite(&b, |m| drop(m.remove(&key)), None);
        assert!(
            ByteBpeTokenizer::from_gguf_bytes(&gone).is_err(),
            "{key} gone"
        );
        let wrong = crate::ckpt::rewrite(
            &b,
            |m| {
                m.insert(key.clone(), MetaValue::Array(vec![MetaValue::U32(1)]));
            },
            None,
        );
        assert!(
            ByteBpeTokenizer::from_gguf_bytes(&wrong).is_err(),
            "{key} type"
        );
    }
}
