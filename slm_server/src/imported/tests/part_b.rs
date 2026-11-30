use super::*;

#[test]
fn a_long_prompt_generates_as_its_truncated_tail_and_never_fails() {
    let m = imported(&llama::tiny_llama_bos_eos());
    let long = "abcdefghijklmnopqrstuvwxyz".repeat(2);
    let ids = m.tok.encode(&long);
    assert!(ids.len() > 16);
    let g = m.generate(&req(&long, 4, &[])).unwrap();
    // 16 - 4 = 12 slots: BOS + the 11 most recent tokens.
    let mut prompt = vec![llama::BOS as usize];
    prompt.extend(&ids[ids.len() - 11..]);
    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut want = m
        .model
        .generate(
            &prompt,
            4,
            &params,
            &[llama::EOS as usize],
            &mut Rng::new(0),
        )
        .unwrap();
    want.retain(|&t| t != llama::EOS as usize);
    assert_eq!((g.n_tokens, g.text), (want.len(), m.tok.decode(&want)));
    // max_tokens beyond the window still answers.
    assert!(m.generate(&req(&long, 99, &[])).is_ok());
}

#[test]
fn score_conditions_on_the_context_and_moves_trailing_space() {
    let m = imported(&llama::tiny_llama_bos_eos());
    let bos = llama::BOS as usize;
    let (s, greedy) = m.score("ab ", "cd").unwrap();
    let mut ids = vec![bos];
    ids.extend(m.tok.encode("ab cd"));
    let ctx = 1 + m.tok.encode("ab").len();
    assert_eq!((s, greedy), m.model.score_from(&ids, ctx, 16).unwrap());
    assert_eq!(s.n_tokens, ids.len() - ctx);
    // An empty context conditions on BOS alone; an empty continuation scores nothing.
    let (s, _) = m.score("", "ab").unwrap();
    assert_eq!(s.n_tokens, m.tok.encode("ab").len());
    assert_eq!(m.score("ab", "").unwrap().0.n_tokens, 0);
    // Without a BOS an empty context is refused.
    let m = imported(&llama::tiny_llama(&[]));
    let e = m.score("", "ab").unwrap_err().to_string();
    assert!(
        e.contains("context is empty and the model prepends no BOS token"),
        "{e}"
    );
    assert_eq!(m.score("a", "b").unwrap().0.n_tokens, 1);
}

#[test]
fn score_falls_back_when_the_joint_encoding_does_not_extend_the_context() {
    // BPE merges nothing here, but an unknown character drops out of the joint encoding:
    // encode("a") = [a], encode("a€") = [a] (no byte tokens) -> not longer, so the
    // continuation is encoded on its own.
    let m = imported(&llama::tiny_llama_bos_eos());
    let (s, _) = m.score("a", "b").unwrap();
    assert_eq!(s.n_tokens, 1);
    let (s, _) = m.score("a", "€").unwrap();
    assert_eq!(s.n_tokens, m.tok.encode("€").len());
}

#[test]
fn greedy_generation_equals_the_library_and_strips_eos() {
    let m = imported(&llama::tiny_llama_bos_eos());
    let mut prompt = vec![llama::BOS as usize];
    prompt.extend(m.tok.encode("ab"));
    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut want = m
        .model
        .generate(
            &prompt,
            6,
            &params,
            &[llama::EOS as usize],
            &mut Rng::new(0),
        )
        .unwrap();
    let g = m.generate(&req("ab", 6, &[])).unwrap();
    want.retain(|&t| t != llama::EOS as usize);
    assert_eq!(g.n_tokens, want.len());
    assert_eq!(g.text, m.tok.decode(&want));
}
