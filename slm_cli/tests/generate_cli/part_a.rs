use super::*;

#[test]
fn cli_generate_stop_list_cuts_output() {
    let free = generate(&["--max-tokens", "30"]);
    let cont = free.trim_end().strip_prefix("the cat").unwrap().to_string();
    // A 3-char stop taken from the middle of the free run spans token boundaries.
    let stop: String = cont.chars().skip(2).take(3).collect();
    assert_eq!(stop.chars().count(), 3, "{free:?}");
    let cut = generate(&["--max-tokens", "30", "--stop", "#none#", "--stop", &stop]);
    // Stops are matched in the continuation only and excluded from the output.
    let at = cont.find(&stop).unwrap();
    assert_eq!(cut.trim_end(), format!("the cat{}", &cont[..at]), "{cut:?}");
}

#[test]
fn cli_generate_stop_alone_uses_the_chars_budget() {
    let free = generate(&["--max-tokens", "40"]);
    // No --max-tokens: the token budget defaults to --chars.
    let capped = generate(&["--stop", "#none#", "--chars", "4"]);
    assert!(
        capped.trim_end().len() < free.trim_end().len(),
        "{capped:?}"
    );
    let cont = capped.trim_end().strip_prefix("the cat").unwrap();
    assert!(cont.chars().count() <= 4 * 4, "{capped:?}");
}

#[test]
fn cli_generate_max_tokens_zero_returns_only_the_seed() {
    assert_eq!(generate(&["--max-tokens", "0"]), "the cat\n");
}

#[test]
fn cli_generate_token_path_prints_once_with_stream() {
    let plain = generate(&["--max-tokens", "12", "--stop", "#none#"]);
    let streamed = generate(&["--max-tokens", "12", "--stop", "#none#", "--stream"]);
    assert_eq!(plain, streamed);
    assert_eq!(streamed.matches("the cat").count(), 1, "{streamed:?}");
}

#[test]
fn cli_generate_stream_with_stop_prints_live_and_equals_the_plain_output() {
    for sampling in [
        &["--temp", "0"][..],
        &["--temp", "1", "--gen-seed", "5"][..],
    ] {
        let with = |extra: &[&str]| {
            let mut a = vec!["--max-tokens", "40"];
            a.extend(sampling);
            a.extend(extra);
            generate(&a)
        };
        let free = with(&[]);
        // A stop string taken from the middle of the free output, so it really fires.
        let cont: Vec<char> = free
            .trim_end()
            .strip_prefix("the cat")
            .unwrap()
            .chars()
            .collect();
        assert!(cont.len() > 12, "{free:?}");
        let stop: String = cont[8..10].iter().collect();
        let plain = with(&["--stop", &stop]);
        let streamed = with(&["--stop", &stop, "--stream"]);
        assert_eq!(plain, streamed);
        assert!(plain.trim_end().len() < free.trim_end().len(), "{plain:?}");
        assert!(!plain["the cat".len()..].contains(&stop), "{plain:?}");
        assert_eq!(streamed.matches("the cat").count(), 1, "{streamed:?}");
        // No stop in play: streaming still equals the plain run.
        assert_eq!(with(&["--stream"]), free);
    }
}
