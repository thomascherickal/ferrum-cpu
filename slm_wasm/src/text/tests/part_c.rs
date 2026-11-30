use super::*;

#[test]
fn next_chunk_error_ends_the_generation() {
    // Drive a BPE stream with a model whose vocabulary is smaller: the sampled id has no
    // embedding row, the step fails, and the generation is dropped.
    let (_, bytes) = trained(false);
    let mut w = TextSlm::from_bytes(&bytes).unwrap();
    w.start("the", &params(40, 1.0, 0, 1.0, 1.0, 1, &[]))
        .unwrap();
    w.slm = GenerativeSLM::from_bytes(&trained_char().1).unwrap();
    let err = (0..200).find_map(|_| w.next_chunk().err());
    assert!(
        err.is_some(),
        "the swapped model should reject a sampled id"
    );
    assert!(w.run.is_none());
    assert_eq!(w.next_chunk(), Ok(None));
}

#[test]
fn generate_and_score_error_on_a_character_outside_a_char_vocabulary() {
    let (_, bytes) = trained_char();
    let w = TextSlm::from_bytes(&bytes).unwrap();
    assert!(w
        .generate("Z☃", &params(3, 0.0, 0, 1.0, 1.0, 0, &[]))
        .is_err());
    assert!(w.score("Z☃").is_err());
}
