use super::*;

#[test]
fn gutenberg_marker_forms_and_truncated_books() {
    // no-space marker form, and the earlier of two forms wins
    let a = "x\n***START OF A***\nbody1\n*** END OF A ***\ny";
    assert_eq!(gutenberg_bodies(a), vec!["body1\n"]);
    // both forms of the START marker present: the earlier one wins
    let e = "***START OF A***\nb1\n*** END OF A ***\n*** START OF B ***\nb2\n***END OF B***";
    assert_eq!(gutenberg_bodies(e), vec!["b1\n", "b2\n"]);
    // START with no newline after it, or no END: whole text passes through
    let b = "x\n*** START OF A ***";
    assert_eq!(gutenberg_bodies(b), vec![b]);
    let c = "*** START OF A ***\nbody with no end";
    assert_eq!(gutenberg_bodies(c), vec![c]);
    // a complete book followed by a truncated one keeps only the complete one
    let d = "*** START OF A ***\nb1\n*** END OF A ***\n*** START OF B ***\nb2";
    assert_eq!(gutenberg_bodies(d), vec!["b1\n"]);
}

#[test]
fn find_marker_offsets_and_non_matches() {
    assert_eq!(find_marker("*** START OF X", "START OF"), Some(0));
    assert_eq!(find_marker("ab***START OF X", "START OF"), Some(2));
    // overlapping stars: the marker starts at the last three of four
    assert_eq!(find_marker("**** START OF X", "START OF"), Some(1));
    // a non-matching `***` earlier must not hide a later match
    assert_eq!(find_marker("*** nope *** END OF", "END OF"), Some(9));
    // multi-byte text before the marker keeps byte offsets valid
    assert_eq!(find_marker("é***END OF", "END OF"), Some(2));
    // two spaces, wrong case, trailing stars only, empty, absent
    assert_eq!(find_marker("***  START OF", "START OF"), None);
    assert_eq!(find_marker("*** start of", "START OF"), None);
    assert_eq!(find_marker("abc***", "START OF"), None);
    assert_eq!(find_marker("", "START OF"), None);
    assert_eq!(find_marker("no markers here", "START OF"), None);
}

/// Regression: `find_marker` scanned to the end of the text for the form that was absent,
/// so splitting N books cost O(N * len). 50k books must now take milliseconds, not minutes.
#[test]
fn many_gutenberg_books_split_in_linear_time() {
    let n = 50_000;
    let mut raw = String::new();
    for i in 0..n {
        raw.push_str(&format!(
            "*** START OF B{i} ***\nbody {i}\n*** END OF B{i} ***\n"
        ));
    }
    let t = std::time::Instant::now();
    let books = gutenberg_bodies(&raw);
    assert_eq!(books.len(), n);
    assert_eq!(books[0], "body 0\n");
    assert_eq!(books[n - 1], format!("body {}\n", n - 1));
    let secs = t.elapsed().as_secs_f32();
    assert!(secs < 5.0, "{n} books took {secs}s");
}
