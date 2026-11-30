use super::*;

#[test]
fn test_bpe_handles_non_ascii_corpus() {
    // The byte-level base vocabulary means non-ASCII text round-trips even
    // though no merge ever spans a whole multi-byte character cleanly.
    let corpus = "café au lait et résumé naïve façade. la fête commence à Genève où \
        les enfants jouent près de la rivière. élégance, créativité, persévérance — \
        des mots français avec des accents variés résonnent dans le café résumé. ";
    let mut rng = Rng::new(91);
    let slm = GenerativeSLM::train_transformer(corpus, 6, 8, 2, 1, 16, 4, 0.01, 16, 300, &mut rng)
        .unwrap();
    assert!(!slm.meta.tokenizer_state.is_empty());

    // Decoding must always yield valid UTF-8 (String guarantees it) and keep
    // the seed prefix intact.
    let out = slm
        .generate("café résumé", 12, 0.6, &mut Rng::new(2))
        .unwrap();
    assert!(
        out.starts_with("café résumé"),
        "non-ASCII seed lost: {out:?}"
    );
}

#[test]
fn test_char_level_path_still_default_when_vocab_zero() {
    // Regression guard: vocab_size 0 keeps the legacy character-level tokenizer
    // (hex class_names, empty tokenizer_state).
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(13);
    let slm =
        GenerativeSLM::train_transformer(corpus, 4, 8, 2, 1, 16, 20, 0.01, 8, 0, &mut rng).unwrap();
    assert!(slm.meta.tokenizer_state.is_empty());
    assert_eq!(slm.meta.output_dim, slm.meta.class_names.len());
}

// ─────────────────────────────────────────────────────────────────────────────
// generate_continuation: returns only the newly generated text
// ─────────────────────────────────────────────────────────────────────────────
#[test]
fn test_generate_continuation_excludes_seed_and_matches_generate() {
    let corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc";
    let mut rng = Rng::new(7);
    let slm =
        GenerativeSLM::train_transformer(corpus, 4, 8, 2, 1, 16, 2, 0.01, 8, 0, &mut rng).unwrap();

    let seed = "abca";
    // Same RNG seed → generate() and generate_continuation() must agree, with
    // the continuation being exactly generate()'s output minus the seed prefix.
    let full = slm.generate(seed, 12, 0.1, &mut Rng::new(99)).unwrap();
    let cont = slm
        .generate_continuation(seed, 12, 0.1, &mut Rng::new(99))
        .unwrap();

    assert!(
        !cont.starts_with(seed),
        "continuation should not repeat the seed"
    );
    assert_eq!(
        cont.chars().count(),
        12,
        "continuation must honour the char budget"
    );
    assert_eq!(
        format!("{seed}{cont}"),
        full,
        "seed + continuation must equal generate()"
    );
}

#[test]
fn test_generate_continuation_bpe_path() {
    let corpus = "the quick brown fox jumps over the lazy dog while the calm river \
        flows past green hills and quiet villages. travelers walk along the winding road. ";
    let mut rng = Rng::new(71);
    let slm = GenerativeSLM::train_transformer(corpus, 8, 8, 2, 1, 16, 4, 0.01, 16, 300, &mut rng)
        .unwrap();

    let seed = "the quick brown";
    let full = slm.generate(seed, 10, 0.4, &mut Rng::new(5)).unwrap();
    let cont = slm
        .generate_continuation(seed, 10, 0.4, &mut Rng::new(5))
        .unwrap();
    assert_eq!(format!("{seed}{cont}"), full);
}
