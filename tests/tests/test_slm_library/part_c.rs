use super::*;

// ─────────────────────────────────────────────────────────────────────────────
// generate_stream: incremental generation
// ─────────────────────────────────────────────────────────────────────────────
#[test]
fn test_generate_stream_concatenates_to_continuation_char_level() {
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(7);
    let slm =
        GenerativeSLM::train_transformer(corpus, 4, 8, 2, 1, 16, 2, 0.01, 8, 0, &mut rng).unwrap();

    let seed = "abca";
    // Drive the streaming API, collecting every fragment.
    let mut streamed = String::new();
    let mut frags = 0usize;
    let full = slm
        .generate_stream(seed, 12, 0.1, &mut Rng::new(55), |frag| {
            streamed.push_str(frag);
            frags += 1;
        })
        .unwrap();

    // The streamed fragments concatenate to exactly the continuation, and the
    // returned string equals generate()'s output for the same RNG seed.
    let reference = slm.generate(seed, 12, 0.1, &mut Rng::new(55)).unwrap();
    assert_eq!(full, reference, "stream return differs from generate()");
    assert_eq!(
        format!("{seed}{streamed}"),
        full,
        "fragments ≠ continuation"
    );
    // Char-level models emit one character per step.
    assert_eq!(streamed.chars().count(), 12);
    assert_eq!(frags, 12, "expected one fragment per generated character");
}

#[test]
fn test_generate_stream_matches_generate_bpe() {
    let corpus = "the quick brown fox jumps over the lazy dog while the calm river \
        flows past green hills and quiet villages. travelers walk along the winding road, \
        telling stories of distant lands, bright stars, and the slow turning of the seasons. ";
    let mut rng = Rng::new(71);
    let slm = GenerativeSLM::train_transformer(corpus, 8, 8, 2, 1, 16, 4, 0.01, 16, 300, &mut rng)
        .unwrap();

    let seed = "the quick brown";
    let mut streamed = String::new();
    let full = slm
        .generate_stream(seed, 24, 0.5, &mut Rng::new(9), |frag| {
            streamed.push_str(frag)
        })
        .unwrap();

    let reference = slm.generate(seed, 24, 0.5, &mut Rng::new(9)).unwrap();
    assert_eq!(
        full, reference,
        "stream return differs from generate() (BPE)"
    );
    // Concatenated fragments equal the continuation (return minus the seed).
    let continuation: String = full.chars().skip(seed.chars().count()).collect();
    assert_eq!(streamed, continuation, "BPE fragments ≠ continuation");
    // No replacement char should ever be streamed for this valid corpus.
    assert!(
        !streamed.contains('\u{FFFD}'),
        "streamed a U+FFFD placeholder"
    );
}

#[test]
fn test_generate_stream_handles_non_ascii_without_replacement_chars() {
    // Byte-level BPE splits multi-byte characters across tokens; streaming must
    // never emit a partial-character placeholder that later changes.
    let corpus = "café au lait et résumé naïve façade. la fête commence à Genève où \
        les enfants jouent près de la rivière. élégance, créativité, persévérance — \
        des mots français avec des accents variés résonnent dans le café résumé. ";
    let mut rng = Rng::new(91);
    let slm = GenerativeSLM::train_transformer(corpus, 6, 8, 2, 1, 16, 4, 0.01, 16, 300, &mut rng)
        .unwrap();

    let seed = "café résumé";
    let mut streamed = String::new();
    let full = slm
        .generate_stream(seed, 20, 0.6, &mut Rng::new(2), |frag| {
            streamed.push_str(frag)
        })
        .unwrap();
    let continuation: String = full.chars().skip(seed.chars().count()).collect();
    assert_eq!(streamed, continuation);
    assert!(
        !streamed.contains('\u{FFFD}'),
        "streamed a U+FFFD placeholder"
    );
}
