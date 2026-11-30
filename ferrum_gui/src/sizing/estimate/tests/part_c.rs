use super::*;

#[test]
fn training_inputs_that_cannot_run_give_a_reason_not_a_number() {
    let h = hw(8, Some(14_000));
    let good = row(64, 64, 4, 2, 256, 512);
    let mut cases = vec![];
    let mut p = good.clone();
    p.num_heads = 3; // 64 % 3 != 0
    cases.push((p, "divisible"));
    let mut p = good.clone();
    p.embed_dim = 0;
    cases.push((p, "Fill in"));
    let mut p = good.clone();
    p.max_tokens = 0; // and epochs 0
    cases.push((p, "epochs"));
    let mut p = good.clone();
    p.embed_dim = 1 << 20;
    p.hidden_dim = 1 << 22;
    p.num_blocks = 4000;
    cases.push((p, "too large"));
    for (p, word) in cases {
        let e = estimate(JobKind::Train, &p, &h, None);
        assert_eq!(e.seconds, None, "{word}");
        assert!(
            e.notes.iter().any(|n| n.contains(word)),
            "{word}: {:?}",
            e.notes
        );
    }
}
