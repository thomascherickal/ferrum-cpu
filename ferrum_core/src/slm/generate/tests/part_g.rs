use super::*;

#[test]
fn generate_until_cuts_after_a_stop_spanning_tokens() {
    let slm = tiny_bpe_slm();
    let p = greedy();
    let free = slm
        .generate_tokens("the cat", 40, &[], &p, &mut Rng::new(1))
        .unwrap()
        .text;
    // A 4-char stop taken from the middle of the free run spans tokens.
    let stop: String = free.chars().skip(3).take(4).collect();
    let want_end = free.find(&stop).unwrap() + stop.len();
    let mut streamed = String::new();
    let out = slm
        .generate_stream_until("the cat", 40, &stop, &p, &mut Rng::new(1), |f| {
            streamed.push_str(f)
        })
        .unwrap();
    assert_eq!(out, format!("the cat{}", &free[..want_end]));
    assert_eq!(streamed, &free[..want_end]);
}

#[test]
fn generate_until_honours_the_char_budget_over_a_later_stop() {
    let slm = tiny_bpe_slm();
    let p = greedy();
    let free = slm
        .generate_tokens("the cat", 40, &[], &p, &mut Rng::new(1))
        .unwrap()
        .text;
    // The stop sits past the 3-char budget: the budget wins.
    let stop: String = free.chars().skip(6).take(3).collect();
    let out = slm
        .generate_until("the cat", 3, &stop, &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(
        out,
        format!("the cat{}", free.chars().take(3).collect::<String>())
    );
}

#[test]
fn generate_continuation_returns_only_continuation() {
    let slm = tiny_bpe_slm();
    let mut rng = Rng::new(42);
    let cont = slm
        .generate_continuation("the cat", 10, 0.0, &mut rng)
        .unwrap();
    assert!(!cont.starts_with("the cat"));
    assert!(!cont.is_empty());
}
