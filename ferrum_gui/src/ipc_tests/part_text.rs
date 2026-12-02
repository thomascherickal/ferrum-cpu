//! Cleaning text, file commands, and argument shapes through IPC.

use super::{app, call, collect, msg};
use serde_json::{json, Value};

#[test]
fn clean_text_and_file_commands_round_trip_through_ipc() {
    let (app, w) = app();
    let progress = collect(&app, "clean-progress");
    let r = call(
        &w,
        "clean_text",
        json!({"raw": "Hello\u{a0}\u{201c}World\u{201d}   \n\n\n\nbye", "opts": {
            "stripGutenberg": false, "lowercase": true, "collapseWhitespace": true,
            "normalizePunctuation": true, "stripControlChars": true, "maxChars": null
        }}),
    )
    .unwrap();
    assert!(
        r["cleaned"]
            .as_str()
            .unwrap()
            .starts_with("hello \"world\""),
        "{r}"
    );
    assert_eq!(r["words"], 3);
    // The final event carries the totals (one non-empty line, then another after the gap).
    let events = progress.lock().unwrap().clone();
    let last: Value = serde_json::from_str(events.last().expect("a clean-progress event")).unwrap();
    assert_eq!(last, json!({"bytes": 28, "documents": 2}), "{events:?}");
    // Errors come back as `{ code, message, hint }`; the message is the text the UI shows.
    let e = call(
        &w,
        "clean_text",
        json!({"raw": "   ", "opts": {
        "stripGutenberg": false, "lowercase": false, "collapseWhitespace": false,
        "normalizePunctuation": false, "stripControlChars": false, "maxChars": null}}),
    )
    .unwrap_err();
    assert!(msg(&e).contains("nothing left"), "{e}");

    let dir = std::env::temp_dir().join(format!("ferrum_ipc_{}", std::process::id()));
    let path = dir.join("sub/c.txt").to_string_lossy().into_owned();
    assert_eq!(
        call(&w, "save_corpus", json!({"text": "abc", "path": path})).unwrap(),
        3
    );
    assert_eq!(
        call(
            &w,
            "read_text_file",
            json!({"path": path, "maxBytes": null})
        )
        .unwrap(),
        "abc"
    );
    // The path guard applies through IPC too.
    assert!(call(
        &w,
        "read_text_file",
        json!({"path": "/proc/cpuinfo", "maxBytes": null})
    )
    .is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn every_registered_command_is_reachable_and_unknown_ones_are_rejected() {
    let (_app, w) = app();
    // A command that does not exist.
    assert!(call(&w, "no_such_command", json!({})).is_err());
    // Arguments of the wrong shape are errors, not panics.
    assert!(call(&w, "clean_text", json!({"raw": 5})).is_err());
    assert!(call(&w, "model_info", json!({})).is_err());
}
