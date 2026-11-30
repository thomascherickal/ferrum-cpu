//! The CLI must reject what it does not understand instead of silently
//! falling back to defaults (review defects #3 and #4).

use std::process::Command;

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .expect("spawn train_transformer");
    let text =
        String::from_utf8_lossy(&out.stderr).to_string() + &String::from_utf8_lossy(&out.stdout);
    (out.status.code().unwrap_or(-1), text)
}

/// A corpus file private to the calling test (a shared path races: `fs::write` truncates it
/// while a parallel test is reading it, which showed up as "corpus is empty").
fn corpus() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "ferrum_cli_strict_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("c.txt");
    std::fs::write(&p, "abc abc abc\n".repeat(50)).unwrap();
    p
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
