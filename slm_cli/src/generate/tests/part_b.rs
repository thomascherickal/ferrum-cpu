use super::*;

#[test]
fn stop_strings_end_the_text_and_are_excluded() {
    let t = Tmp::new("generate_stop");
    let slm = GenerativeSLM::load(&micro_model(&t, "m.gguf")).unwrap();
    let free = text(
        &slm,
        &["--max-tokens", "30", "--gen-seed", "3", "--temp", "0"],
    );
    // Stop on a character the free run produced: the stopped text is a strict prefix.
    let stop = free[2..].chars().next().unwrap().to_string();
    let cut = text(
        &slm,
        &[
            "--max-tokens",
            "30",
            "--gen-seed",
            "3",
            "--temp",
            "0",
            "--stop",
            &stop,
        ],
    );
    assert!(!cut[2..].contains(&stop), "{cut:?} still holds {stop:?}");
    assert!(
        free.starts_with(&cut) && cut.len() < free.len(),
        "{cut:?} vs {free:?}"
    );
    let mut streamed = vec![
        "--max-tokens",
        "30",
        "--gen-seed",
        "3",
        "--temp",
        "0",
        "--stop",
        &stop,
    ];
    streamed.push("--stream");
    assert_eq!(text(&slm, &streamed), cut);
}
