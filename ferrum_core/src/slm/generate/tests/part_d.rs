use super::*;

#[test]
fn generate_tokens_stops_at_first_stop_and_excludes_it() {
    let slm = tiny_bpe_slm();
    let p = greedy();
    let free = slm
        .generate_tokens("the cat", 40, &[], &p, &mut Rng::new(1))
        .unwrap();
    // Pick a stop string that greedy decoding is known to produce.
    let stop = free.text.chars().skip(3).take(2).collect::<String>();
    let g = slm
        .generate_tokens(
            "the cat",
            40,
            &["#never#".into(), String::new(), stop.clone()],
            &p,
            &mut Rng::new(1),
        )
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Stop);
    assert!(
        !g.text.contains(&stop),
        "stop string must be excluded: {:?}",
        g.text
    );
    assert!(free.text.starts_with(&g.text));
    // Only empty stops: they never fire.
    let none = slm
        .generate_tokens("the cat", 10, &[String::new()], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(none.stop_reason, StopReason::MaxTokens);
}

#[test]
fn generate_tokens_stop_spanning_tokens_and_earliest_wins() {
    let slm = tiny_char_slm(); // one token per char
    let p = greedy();
    let free = slm
        .generate_tokens("ab", 12, &[], &p, &mut Rng::new(1))
        .unwrap();
    // One token per char, so a 2-char stop always spans two tokens.
    let early: String = free.text.chars().skip(1).take(2).collect();
    let late: String = free.text.chars().skip(6).take(2).collect();
    let at = free.text.find(&early).unwrap();
    let g = slm
        .generate_tokens("ab", 12, std::slice::from_ref(&early), &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.stop_reason, StopReason::Stop);
    assert_eq!(g.text, &free.text[..at]);
    assert_eq!(
        g.n_tokens,
        at + 2,
        "the token completing the stop is counted"
    );
    // Several stops: the earliest position in the text wins, whatever the list order.
    let cut = free
        .text
        .find(&early)
        .unwrap()
        .min(free.text.find(&late).unwrap());
    let g2 = slm
        .generate_tokens(
            "ab",
            12,
            &[late.clone(), early.clone()],
            &p,
            &mut Rng::new(1),
        )
        .unwrap();
    assert_eq!(g2.text, &free.text[..cut]);
    let g3 = slm
        .generate_tokens("ab", 12, &[early, late], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g3, g2);
}

#[test]
fn generate_tokens_char_level_paths() {
    let slm = tiny_char_slm();
    let p = greedy();
    // Empty prompt starts from BOS.
    let g = slm
        .generate_tokens("", 5, &[], &p, &mut Rng::new(1))
        .unwrap();
    assert_eq!(g.n_tokens, 5);
    assert_eq!(g.text.chars().count(), 5);
    // Unknown prompt chars are an error, not id 0.
    assert!(slm
        .generate_tokens("xyz", 5, &[], &p, &mut Rng::new(1))
        .is_err());
}
