use super::*;

#[test]
fn a_token_file_corpus_uses_its_vocabulary_and_says_ram_does_not_scale() {
    let mut p = defaults();
    p.corpus_tokens = Some(5_000_000_000);
    p.corpus_documents = Some(1_000_000);
    p.corpus_vocab = Some(1024);
    p.tokenizer_path = "tok.gguf".into();
    let r = preflight(&p, &hw(Some(8_000)), None);
    let want = TransformerNet::check_size(1024, 16, 32, 64, 2).unwrap() as u64;
    assert_eq!(
        r.params,
        Some(want),
        "the file's vocabulary, not the Vocab field (512)"
    );
    let c = r.corpus.clone().unwrap();
    assert_eq!(
        (c.tokens, c.documents, c.vocab, c.ram_scales_with_corpus),
        (5_000_000_000, 1_000_000, 1024, false)
    );
    assert!(c
        .note
        .contains("does not depend on how large the corpus is"));
    assert!(r.problems.is_empty() && r.fits_in_ram, "{r:?}");
    // 5 billion tokens or 5 thousand: the same RAM.
    p.corpus_tokens = Some(5_000);
    let small = preflight(&p, &hw(Some(8_000)), None);
    assert_eq!(small.peak_ram_mb, r.peak_ram_mb);
    assert!(r.seconds.unwrap() > small.seconds.unwrap());
    // A token file is BPE: Vocab 0 and a missing tokenizer file are problems the run would hit.
    p.vocab_size = 0;
    p.tokenizer_path = String::new();
    let bad = preflight(&p, &hw(Some(8_000)), None);
    assert_eq!(bad.problems.len(), 2, "{bad:?}");
    assert!(
        bad.problems[0].contains("BPE-tokenized") && bad.problems[1].contains("Tokenizer file")
    );
    // The llama.cpp verdict follows the file's vocabulary: it is BPE, so it runs.
    assert!(bad.llama_cpp.runs);
    // Small text corpora (< 8 MiB) have no corpus card; large BPE text corpora (>= 8 MiB)
    // report that they are streamed from disk.
    assert!(preflight(&defaults(), &hw(None), None).corpus.is_none());
    let mut big_text = defaults();
    big_text.corpus_bytes = Some(ferrum_core::STREAM_CORPUS_THRESHOLD + 1024);
    let big_pf = preflight(&big_text, &hw(Some(8_000)), None);
    let big_c = big_pf.corpus.unwrap();
    assert!(!big_c.ram_scales_with_corpus);
    assert!(big_c.note.contains("streamed directly from disk"));
}

#[test]
fn invalid_forms_list_their_problems_instead_of_numbers() {
    let mut p = defaults();
    p.num_heads = 3; // 32 is not divisible by 3
    let r = preflight(&p, &hw(Some(8_000)), None);
    assert!(
        r.problems.iter().any(|m| m.contains("divisible by heads")),
        "{r:?}"
    );
    assert!(r.params.is_none() && r.peak_ram_mb.is_none() && r.fits_in_ram);

    let mut p = defaults();
    p.epochs = 0;
    assert!(!preflight(&p, &hw(None), None).problems.is_empty());
    p.max_tokens = 1_000_000; // a token budget replaces the epochs
    assert!(preflight(&p, &hw(None), None).problems.is_empty());

    let mut p = defaults();
    p.num_blocks = 0;
    assert!(preflight(&p, &hw(None), None)
        .problems
        .iter()
        .any(|m| m.contains("at least 1")));

    // Absurd sizes are an error message, not an allocation or a panic.
    let mut p = defaults();
    p.embed_dim = 1 << 20;
    p.hidden_dim = 1 << 20;
    p.num_heads = 4;
    let r = preflight(&p, &hw(Some(8_000)), None);
    assert!(r.problems.iter().any(|m| m.contains("too large")), "{r:?}");
    assert!(r.params.is_none());
}
