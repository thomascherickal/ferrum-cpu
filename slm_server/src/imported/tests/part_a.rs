use super::*;

#[test]
fn rolling_prepends_bos_when_the_gguf_defines_one() {
    let m = imported(&llama::tiny_llama_bos_eos());
    let ids = m.tok.encode("abc");
    let s = m.score_rolling("abc").unwrap();
    let mut with_bos = vec![llama::BOS as usize];
    with_bos.extend(&ids);
    assert_eq!(s, m.model.score_rolling(&with_bos, 16).unwrap());
    assert_eq!(s.n_tokens, ids.len());
    // Without a BOS the first token is not scored.
    let m = imported(&llama::tiny_llama(&[]));
    let s = m.score_rolling("abc").unwrap();
    assert_eq!(s, m.model.score_rolling(&ids, 16).unwrap());
    assert_eq!(s.n_tokens, ids.len() - 1);
    assert_eq!(m.score_rolling("").unwrap().n_tokens, 0);
}

#[test]
fn scoring_bos_follows_add_bos_token() {
    let with = |add: bool| {
        imported(&llama::tiny_llama(&[
            ("tokenizer.ggml.bos_token_id", MetaValue::U32(llama::BOS)),
            ("tokenizer.ggml.add_bos_token", MetaValue::Bool(add)),
        ]))
    };
    let (on, off) = (with(true), with(false));
    let ids = on.tok.encode("ab");
    let (a, b) = (
        on.score_rolling("ab").unwrap(),
        off.score_rolling("ab").unwrap(),
    );
    // add_bos_token=true: BOS conditions the first token, which is scored.
    let mut bos_ids = vec![llama::BOS as usize];
    bos_ids.extend(&ids);
    assert_eq!(a, on.model.score_rolling(&bos_ids, 16).unwrap());
    assert_eq!(a.n_tokens, 2);
    // add_bos_token=false: no BOS despite the id, so the first token is not scored.
    assert_eq!(b, off.model.score_rolling(&ids, 16).unwrap());
    assert_eq!(b.n_tokens, 1);
    assert_ne!(a.logprob, b.logprob);
    // The same rule for a continuation: an empty context needs the BOS.
    assert_eq!(on.score("", "ab").unwrap().0.n_tokens, 2);
    let e = off.score("", "ab").unwrap_err().to_string();
    assert!(
        e.contains("context is empty and the model prepends no BOS token"),
        "{e}"
    );
}

#[test]
fn the_scoring_window_is_capped_at_512() {
    assert_eq!(score_window(16), 16);
    assert_eq!(score_window(512), 512);
    assert_eq!(score_window(8192), 512);
}

#[test]
fn prompts_are_cut_from_the_left_to_leave_room_for_max_tokens() {
    let ids: Vec<usize> = (100..120).collect();
    // Fits: untouched.
    assert_eq!(truncate_prompt(ids[..4].to_vec(), 0, 16, 8), ids[..4]);
    // Cut to ctx - max_new most recent tokens.
    assert_eq!(truncate_prompt(ids.clone(), 0, 16, 6), ids[10..]);
    // The BOS stays in front and counts against the budget.
    let mut want = vec![100];
    want.extend(&ids[11..]);
    assert_eq!(truncate_prompt(ids.clone(), 1, 16, 6), want);
    // max_tokens that fills the window alone cannot be honoured: the window less one slot.
    assert_eq!(truncate_prompt(ids.clone(), 0, 16, 99), ids[5..]);
    let mut want = vec![100];
    want.extend(&ids[6..]);
    assert_eq!(truncate_prompt(ids.clone(), 1, 16, 16), want);
    assert_eq!(truncate_prompt(ids.clone(), 0, 16, 15), ids[19..]);
    assert_eq!(truncate_prompt(ids.clone(), 1, 16, 15), vec![100, 119]);
    assert_eq!(truncate_prompt(ids.clone(), 0, 16, 0), ids[5..]);
    assert!(truncate_prompt(vec![], 0, 16, 4).is_empty());
}
