use super::*;

/// A stop string may start in one token and end in a later one; whatever the alignment, the
/// output is cut exactly at its first occurrence (both generation paths), and with several
/// stops at whichever occurs first.
#[test]
fn stop_strings_cut_at_the_first_occurrence_at_every_alignment() {
    for slm in [tiny_bpe_slm(), tiny_char_slm()] {
        let p = SamplingParams::with_temperature(0.0);
        let seed = if slm.meta.tokenizer_state.is_empty() {
            "abc"
        } else {
            "the cat"
        };
        let free = slm
            .generate_tokens(seed, 48, &[], &p, &mut Rng::new(1))
            .unwrap()
            .text;
        let chars: Vec<char> = free.chars().collect();
        assert!(chars.len() >= 20, "{free:?}");
        for len in [1usize, 2, 3, 5] {
            for k in 0..chars.len() - len {
                let stop: String = chars[k..k + len].iter().collect();
                let want: String = free[..free.find(&stop).unwrap()].to_string();
                let g = slm
                    .generate_tokens(seed, 48, std::slice::from_ref(&stop), &p, &mut Rng::new(1))
                    .unwrap();
                assert_eq!(g.text, want, "stop {stop:?} at {k}");
                assert_eq!(g.stop_reason, StopReason::Stop);
                let legacy = slm
                    .generate_until(seed, 48, &stop, &p, &mut Rng::new(1))
                    .unwrap();
                assert!(
                    legacy.starts_with(&format!("{seed}{want}")),
                    "legacy {legacy:?} vs {seed}{want}"
                );
                // With several stops, generation halts when the first one completes and the
                // text is cut at the earliest start among those present then (HF / lm-eval).
                let other: String = chars[(k + len).min(chars.len() - 1)..]
                    .iter()
                    .take(2)
                    .collect();
                for stops in [
                    vec![stop.clone(), other.clone()],
                    vec![other.clone(), stop.clone()],
                ] {
                    let both = slm
                        .generate_tokens(seed, 48, &stops, &p, &mut Rng::new(1))
                        .unwrap();
                    let halt = (1..=chars.len())
                        .map(|n| chars[..n].iter().collect::<String>())
                        .find(|pre| stops.iter().any(|s| pre.contains(s.as_str())))
                        .unwrap();
                    let cut = stops
                        .iter()
                        .filter_map(|s| halt.find(s.as_str()))
                        .min()
                        .unwrap();
                    assert_eq!(both.text, halt[..cut], "{stops:?}");
                }
            }
        }
    }
}
