//! The functional-matrix guard: every `train_transformer` subcommand is driven through the real
//! binary by some `slm_cli/tests/*.rs`, and every `ferrum-serve` route by the HTTP end-to-end
//! test. A new subcommand or route cannot land without one.

use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

/// A module's source: `x.rs`, or, once split, every file of `x/` except its tests.
fn read(rel: &str) -> String {
    match std::fs::read_to_string(root().join(rel)) {
        Ok(text) => text,
        Err(_) => read_tree(rel.trim_end_matches(".rs"), true),
    }
}

/// The text of every `.rs` file under `rel` (one file, or a directory searched recursively, so a
/// test split into `x/main.rs` + parts still counts), sorted and joined.
fn read_tree(rel: &str, skip_tests: bool) -> String {
    let base = root();
    let (mut files, mut stack) = (Vec::new(), vec![base.join(rel)]);
    while let Some(p) = stack.pop() {
        if p.is_dir() {
            stack.extend(std::fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
        } else if p.extension().is_some_and(|x| x == "rs") {
            let rel_p = p.strip_prefix(&base).unwrap_or(&p);
            if !(skip_tests && rel_p.to_string_lossy().contains("test")) {
                files.push(p);
            }
        }
    }
    files.sort();
    assert!(!files.is_empty(), "{rel}: no .rs files");
    let text: Vec<String> = files
        .iter()
        .map(|p| std::fs::read_to_string(p).unwrap())
        .collect();
    text.join("\n")
}

/// The text of every test under `slm_cli/tests/`.
fn cli_tests() -> String {
    read_tree("slm_cli/tests", false)
}

/// The first double-quoted string of `line`, if any.
fn first_quoted(line: &str) -> Option<&str> {
    let start = line.find('"')? + 1;
    let len = line[start..].find('"')?;
    Some(&line[start..start + len])
}

/// The canonical subcommand names: the first quoted string of each match arm of `spec_for`.
fn subcommands() -> Vec<String> {
    let src = read("slm_cli/src/args.rs");
    let body = src
        .split("pub(crate) fn spec_for")
        .nth(1)
        .and_then(|rest| rest.split("_ => return None").next())
        .expect("spec_for in slm_cli/src/args.rs");
    body.lines()
        .filter(|l| l.contains("=>"))
        .filter_map(first_quoted)
        .map(String::from)
        .collect()
}

/// Whether `tests` passes `name` to the binary as a subcommand: the first element of an argument
/// array (`["name"`, `&["name"`, `vec!["name"`) or `.arg("name")`. A quoted mention elsewhere (an
/// assertion, a later argument) does not count.
fn invokes(tests: &str, name: &str) -> bool {
    tests.contains(&format!("[\"{name}\"")) || tests.contains(&format!(".arg(\"{name}\")"))
}

/// The paths of the `.route("…"` calls in `slm_server/src/http.rs` outside its test module.
fn routes() -> Vec<String> {
    let src = read("slm_server/src/http.rs");
    let code = src.split("#[cfg(test)]\nmod tests {").next().unwrap();
    code.split(".route(")
        .skip(1)
        .map(str::trim_start)
        .filter(|after| after.starts_with('"'))
        .filter_map(first_quoted)
        .map(String::from)
        .collect()
}

mod part_a;
