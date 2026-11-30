use super::*;

#[test]
fn a_token_file_corpus_has_no_tokenizing_time_and_uses_its_own_vocabulary() {
    let h = hw(8, Some(14_000));
    // The same corpus as text (1 MB, 512 vocab) and as a token file of the tokens it would give.
    let text = JobParams {
        corpus_bytes: Some(1_000_000),
        max_tokens: 0,
        epochs: 3,
        ..row(16, 32, 4, 2, 64, 512)
    };
    let tokens = (1_000_000.0 / bytes_per_token(512)) as u64;
    let file = JobParams {
        corpus_tokens: Some(tokens),
        corpus_vocab: Some(512),
        corpus_bytes: Some(2 * tokens), // the file is ids, not text: its size must not be used
        ..text.clone()
    };
    let (t, f) = (
        estimate(JobKind::Train, &text, &h, None),
        estimate(JobKind::Train, &file, &h, None),
    );
    // Same tokens trained; only the tokenizer time differs.
    let tokenizer_s = 1_000_000.0 / 1024.0 * TOKENIZE_MS_PER_KB / 1000.0;
    let (st, sf) = (secs(&t), secs(&f));
    assert!((st - sf - tokenizer_s).abs() < 0.01, "{st} {sf}");
    assert!(f
        .notes
        .iter()
        .any(|n| n.contains("RAM does not grow with the corpus size")));
    assert!(!t.notes.iter().any(|n| n.contains("Token file")));
    assert_eq!(
        t.peak_ram_mb, f.peak_ram_mb,
        "RAM is the net and the minibatch either way"
    );
    // The token file's vocabulary decides the net, not the Vocab field.
    let other = JobParams {
        vocab_size: 0,
        ..file.clone()
    };
    assert_eq!(
        estimate(JobKind::Train, &other, &h, None).peak_ram_mb,
        f.peak_ram_mb
    );
    // And a file 100 times longer takes 100 times longer to train but needs the same RAM.
    let big = JobParams {
        corpus_tokens: Some(tokens * 100),
        ..file
    };
    let b = estimate(JobKind::Train, &big, &h, None);
    assert!((secs(&b) / secs(&f) - 100.0).abs() < 1.0);
    assert_eq!(b.peak_ram_mb, f.peak_ram_mb);
}

#[test]
fn tokenize_needs_an_input_then_scales_with_its_size_with_flat_ram() {
    let h = hw(8, Some(14_000));
    let with = |bytes: u64| JobParams {
        input_bytes: Some(bytes),
        ..JobParams::default()
    };
    assert!(estimate(JobKind::Tokenize, &JobParams::default(), &h, None)
        .seconds
        .is_none());
    // 20.2 MB measured 1.49 s on the reference machine.
    let s = secs(&estimate(JobKind::Tokenize, &with(20_190_677), &h, None));
    assert!((1.4..=2.0).contains(&s), "{s}");
    let big = estimate(JobKind::Tokenize, &with(20_000_000_000), &h, None);
    assert_eq!(
        big.peak_ram_mb,
        estimate(JobKind::Tokenize, &with(1), &h, None).peak_ram_mb
    );
    assert_eq!(big.threads_used, 1);
}

#[test]
fn serve_start_needs_a_model_then_scales_with_its_size_and_holds_twice_the_file() {
    let h = hw(8, Some(14_000));
    let with = |bytes: u64| JobParams {
        slm: Some(SlmFacts {
            file_bytes: bytes,
            ..SlmFacts::default()
        }),
        ..JobParams::default()
    };
    assert!(estimate(JobKind::Serve, &JobParams::default(), &h, None)
        .seconds
        .is_none());
    let small = estimate(JobKind::Serve, &with(1_000_000), &h, None);
    let big = estimate(JobKind::Serve, &with(2_000_000_000), &h, None);
    assert!(secs(&small) < 0.1 && secs(&big) > 5.0, "{small:?} {big:?}");
    assert!((big.peak_ram_mb.unwrap() - 2.0 * 2_000_000_000.0 / 1048576.0).abs() < 1.0);
    // 14 GB free: 4 GB of file fits, 20 GB does not.
    assert!(estimate(JobKind::Serve, &with(4_000_000_000), &h, None).fits_in_ram);
    assert!(!estimate(JobKind::Serve, &with(20_000_000_000), &h, None).fits_in_ram);
}
