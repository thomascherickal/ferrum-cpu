//! `LlamaModel::score_from`: scores only the continuation and reports whether it is the model's
//! own greedy path, checked against the manual reference (`llama_ref`).
mod llama_ref;

use llama_ref::{manual, model};

#[test]
fn score_from_scores_only_the_continuation_and_reports_greedy() {
    let m = model();
    let ids: Vec<usize> = (0..12).map(|i| (i * 7 + 3) % 10).collect();
    // From 1 it is score_rolling, bit for bit.
    let (s, _) = m.score_from(&ids, 1, 8).unwrap();
    assert_eq!(s, m.score_rolling(&ids, 8).unwrap());
    // From 7 (a window of 8): targets 7..12, the first window starting at 0, then at 5.
    let (s, greedy) = m.score_from(&ids, 7, 8).unwrap();
    assert_eq!(s.n_tokens, 5);
    let want = manual(&m, &ids, &[(7, 0), (8, 0), (9, 5), (10, 5), (11, 5)]);
    assert!((s.logprob - want).abs() < 1e-4, "{} vs {want}", s.logprob);
    assert!(!greedy, "an arbitrary sequence is not the argmax path");
    // The model's own greedy continuation is.
    let v = m.cfg.vocab_size;
    let mut path = vec![3usize, 1];
    for _ in 0..4 {
        let l = m.forward_tokens(&path).unwrap();
        let row = &l.data[(path.len() - 1) * v..path.len() * v];
        let best = (0..v).fold(0, |b, i| if row[i] > row[b] { i } else { b });
        path.push(best);
    }
    assert!(m.score_from(&path, 2, m.cfg.context_len).unwrap().1);
    // Nothing to score; a bad window is still refused.
    let (s, greedy) = m.score_from(&ids, ids.len(), 8).unwrap();
    assert_eq!((s.logprob, s.n_tokens, greedy), (0.0, 0, true));
    assert!(m.score_from(&ids, 1, 1).is_err());
}
