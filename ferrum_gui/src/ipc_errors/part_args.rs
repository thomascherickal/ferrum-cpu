//! Bad arguments for every command, and the commands that take none.

use super::arg_table::{arg_table, NO_ARGS};
use crate::ipc_tests::{app, call, handler_commands};
use serde_json::{json, Value};

#[test]
fn every_argument_of_every_command_is_checked_before_it_runs() {
    let (_app, w) = app();
    let table = arg_table();
    let mut known: Vec<&str> = table.iter().map(|(c, _)| *c).chain(NO_ARGS).collect();
    known.sort_unstable();
    let mut registered = handler_commands(include_str!("../lib.rs"));
    registered.sort_unstable();
    assert_eq!(
        known, registered,
        "a new command needs its arguments listed here"
    );
    for (cmd, args) in &table {
        for bad in 0..args.len() {
            // Valid values before the argument under test, then a boolean in its place.
            let mut body = serde_json::Map::new();
            for (name, v) in &args[..bad] {
                body.insert((*name).into(), v.clone());
            }
            body.insert(args[bad].0.into(), json!(true));
            let e = call(&w, cmd, Value::Object(body)).unwrap_err();
            let text = e.to_string();
            assert!(text.contains(args[bad].0), "{cmd}: {text}");
        }
    }
}

#[test]
fn commands_without_arguments_answer_through_ipc() {
    let (_app, w) = app();
    assert_eq!(
        call(&w, "serve_status", json!({})).unwrap()["running"],
        false
    );
    // Stopping a server that is not running is not an error.
    let stopped = call(&w, "serve_stop", json!({})).unwrap();
    assert_eq!(
        (stopped["running"].clone(), stopped["requests"].clone()),
        (json!(false), json!(0))
    );
    let sets = call(&w, "list_datasets", json!({})).unwrap();
    assert!(sets
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["id"] == "tinystories-valid"));
    let cap = call(&w, "capability_report", json!({})).unwrap();
    assert!(cap["memBwGbps"].as_f64().unwrap() > 0.0, "{cap}");
    assert!(cap["loadInt8"].as_f64().is_some(), "{cap}");
}
