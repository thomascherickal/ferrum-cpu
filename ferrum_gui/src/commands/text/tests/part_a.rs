use super::*;

#[test]
fn chunked_cleaning_equals_clean_corpus_for_every_chunk_size_and_option_mix() {
    for all in [false, true] {
        for max in [None, Some(40)] {
            let o = opts(all, max);
            let options = CleanOptions {
                strip_gutenberg: o.strip_gutenberg,
                lowercase: o.lowercase,
                collapse_whitespace: o.collapse_whitespace,
                normalize_punctuation: o.normalize_punctuation,
                strip_control_chars: o.strip_control_chars,
                max_chars: max,
            };
            for chunk in [1, 7, 40, 1 << 20] {
                let got = clean_with_progress(SAMPLE, &options, chunk, &mut |_, _| {});
                assert_eq!(got, clean_corpus(SAMPLE, &options), "{all} {max:?} {chunk}");
            }
        }
    }
    // Nothing to clean: no chunk, no progress, empty result.
    let mut calls = 0;
    let o = CleanOptions::default();
    assert_eq!(clean_with_progress("", &o, 8, &mut |_, _| calls += 1), "");
    assert_eq!(calls, 0);
}

#[test]
fn clean_emits_progress() {
    let raw = "alpha\n\nbeta gamma\ndelta\n".repeat(50);
    // A clock 30 ms later at every check: a throttled stream, then the final event.
    let mut ms = 0;
    let mut th = Throttle::new(|| {
        ms += 30;
        ms
    });
    let mut ev: Vec<(u64, u64)> = Vec::new();
    let mut o = opts(false, None);
    o.collapse_whitespace = true;
    let r = clean_text_with(&raw, o, &mut th, &mut |b, d| ev.push((b, d))).unwrap();
    assert!(r.words > 0);
    // One event per chunk would be 1 here (the text is one 256 KiB chunk): the chunk's
    // event and the final one carry the totals and the 150 non-empty lines.
    let last = *ev.last().unwrap();
    assert_eq!(last, (raw.len() as u64, 150));
    assert!(ev.windows(2).all(|w| w[0].0 <= w[1].0), "{ev:?}");
}

#[test]
fn clean_progress_is_throttled_but_the_final_event_always_goes_out() {
    // 4 lines, 1-byte chunks => many checks, all at the same instant.
    let mut th = Throttle::new(|| 0);
    let mut ev = Vec::new();
    let options = CleanOptions::default();
    let mut sink = |b, d| ev.push((b, d));
    let mut last = (0, 0);
    clean_with_progress("a\nb\nc\nd\n", &options, 1, &mut |b, d| {
        last = (b, d);
        if th.ready() {
            sink(b, d);
        }
    });
    sink(last.0, last.1);
    // The burst passed one event (the first); the final one is extra and carries the totals.
    assert_eq!(ev, [(2, 1), (8, 4)]);
}

#[test]
fn an_empty_result_is_still_an_error_after_the_final_event() {
    let mut th = Throttle::new(|| 0);
    let mut ev = Vec::new();
    let e = clean_text_with("   \n", opts(false, None), &mut th, &mut |b, d| {
        ev.push((b, d))
    })
    .unwrap_err();
    assert!(e.contains("nothing left"), "{e}");
    assert_eq!(ev.last(), Some(&(4, 0)));
}
