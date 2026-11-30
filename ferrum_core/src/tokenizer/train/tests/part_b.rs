use super::*;

#[test]
fn doc_separator_becomes_eos_when_registered() {
    let corpus = docs_corpus();
    let tok = ByteBpeTokenizer::train_with_docs(&corpus, 300).unwrap();
    assert_eq!(tok.vocab_size(), 300);
    let eos = tok.eos_id().expect("EOS registered");
    assert_eq!(DOC_SEP, TOK_EOS);
    let ids = tok.encode_docs("a.<|endoftext|>b.");
    assert_eq!(ids.iter().filter(|&&i| i == eos).count(), 1);
    assert_eq!(tok.decode(&ids), "a.b.");
    // The separator never leaks into the learned merges.
    assert!(!tok.encode(&corpus).contains(&eos));
    assert!(tok.encode_docs(&corpus).contains(&eos));
}

#[test]
fn train_with_docs_without_separator_equals_plain_training() {
    let corpus = "abc abc abc abd abd abd ".repeat(10);
    let plain = ByteBpeTokenizer::train(&corpus, 262).unwrap();
    let docs = ByteBpeTokenizer::train_with_docs(&corpus, 262).unwrap();
    assert_eq!(plain.encode_state(), docs.encode_state());
    // Vocab below the irreducible minimum still errors through the wrapper.
    assert!(ByteBpeTokenizer::train_with_docs("<|endoftext|>", 256).is_err());
}

#[test]
fn merges_never_cross_pretokenized_chunks() {
    // "ab" appears only across the chunk boundary of "a" + " b"-style splits
    let tok = ByteBpeTokenizer::train(&"a,b ".repeat(30), 300).unwrap();
    let ids = tok.encode("a,b");
    for id in ids {
        let bytes = tok.token_bytes(id).expect("every id has bytes");
        let has_both = bytes.len() > 1 && bytes.contains(&b'a') && bytes.contains(&b',');
        assert!(
            !has_both,
            "token {id} spans letter and punctuation: {bytes:?}"
        );
    }
}

#[test]
fn eos_reservation_edge_cases() {
    // 257 = 256 bytes + EOS and nothing else
    let t = ByteBpeTokenizer::train("aaaa bbbb", 257).unwrap();
    assert_eq!(
        (t.vocab_size(), t.eos_id(), t.num_special()),
        (257, Some(256), 1)
    );
    assert_eq!(t.gguf_merges(), Vec::<String>::new());
    assert_eq!(t.gguf_token_types().last(), Some(&3));
    // EOS lands directly after the last merge, wherever training stopped
    let t = ByteBpeTokenizer::train("ab", 400).unwrap();
    assert_eq!(
        t.vocab_size(),
        257,
        "no repeated pair -> no merges, still EOS"
    );
    assert_eq!(t.eos_id(), Some(256));
    let t = small_tok();
    assert_eq!(t.eos_id(), Some(t.vocab_size() - 1));
    assert!(t.vocab_size() <= 290);
    assert_eq!(
        t.decode(&[t.eos_id().unwrap()]),
        "",
        "EOS decodes to nothing"
    );
    assert_eq!(t.pad_id(), None);
    assert_eq!(t.unk_id(), None);
    assert_eq!(t.bos_id(), None);
    assert!(!t.encode("<|endoftext|>").contains(&t.eos_id().unwrap()));
}
