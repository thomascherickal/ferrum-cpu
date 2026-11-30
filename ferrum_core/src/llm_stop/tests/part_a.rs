use super::*;

#[test]
fn earliest_stop_scans_from_a_char_boundary() {
    let s = stops(&["c", "ab"]);
    assert_eq!(earliest_stop("xxabc", 0, &s), Some(2));
    assert_eq!(earliest_stop("xxabc", 3, &s), Some(4));
    assert_eq!(earliest_stop("xx", 9, &s), None);
    // `from` inside a multi-byte character is floored to its start.
    assert_eq!(earliest_stop("\u{e9}c", 1, &s), Some(2));
}

#[test]
fn a_stop_inside_one_token_cuts_before_it() {
    let t = tok();
    let s = stops(&["cd"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    assert_eq!(feed(&mut m, &ids("abcde")), Some(4));
    assert_eq!(m.cut(), Some("ab"));
}

#[test]
fn a_stop_spanning_two_tokens_matches_and_the_end_matches() {
    let t = tok();
    let s = stops(&["bc"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    assert_eq!(feed(&mut m, &ids("abc")), Some(3), "stop at the very end");
    assert_eq!(m.cut(), Some("a"));
    let s = stops(&["a"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    assert_eq!(feed(&mut m, &ids("abc")), Some(1));
    assert_eq!(m.cut(), Some(""), "a stop at the start leaves nothing");
}

#[test]
fn no_match_means_no_cut_and_a_held_back_prefix_is_released() {
    let t = tok();
    let s = stops(&["abc"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    // "ab" is a prefix of the stop, but "abd" completes nothing.
    assert_eq!(feed(&mut m, &ids("abdef")), None);
    assert_eq!(m.cut(), None);
}

#[test]
fn the_earliest_stop_wins_whatever_its_position_in_the_list() {
    let t = tok();
    let s = stops(&["de", "bc"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    assert_eq!(feed(&mut m, &ids("abcde")), Some(3));
    assert_eq!(m.cut(), Some("a"));
}

#[test]
fn no_stops_or_only_empty_ones_never_match() {
    let t = tok();
    for list in [stops(&[]), stops(&[""])] {
        let mut m = StopMatcher::new(&t, 0, &list);
        assert_eq!(feed(&mut m, &ids("abc")), None);
        assert_eq!(m.cut(), None);
    }
}

#[test]
fn a_stop_after_a_multi_byte_character_matches() {
    let t = tok();
    let s = stops(&["\u{e9}b"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    // a, Ã, ©, b: the character is incomplete after Ã and whole after ©.
    assert_eq!(feed(&mut m, &[0, 26, 27, 1]), Some(4));
    assert_eq!(m.cut(), Some("a"));
    let s = stops(&["\u{e9}"]);
    let mut m = StopMatcher::new(&t, 0, &s);
    assert_eq!(feed(&mut m, &[0, 26, 27, 1]), Some(3));
    assert_eq!(m.cut(), Some("a"));
}

#[test]
fn continuation_text_decodes_after_the_anchor() {
    let t = tok();
    assert_eq!(continuation_text(&t, 0, &ids("bc")), "bc");
}
