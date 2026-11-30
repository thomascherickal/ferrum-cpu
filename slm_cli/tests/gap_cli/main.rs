//! Pins for CLI gaps found while exploring the pipeline end to end. Ignored tests record a
//! known gap (see .superpowers/sdd/gap-ledger.md); un-ignore when fixed.

use std::path::PathBuf;
use std::process::Command;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gap_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tt(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_train_transformer"))
        .args(args)
        .output()
        .unwrap()
}

fn tiny_train(dir: &std::path::Path, extra: &[&str]) -> std::process::Output {
    let corpus = dir.join("c.txt");
    std::fs::write(&corpus, "the cat sat on the mat. ".repeat(40)).unwrap();
    let model = dir.join("m.bin");
    let mut a = vec![
        "train",
        corpus.to_str().unwrap(),
        model.to_str().unwrap(),
        "--epochs",
        "1",
        "--context",
        "8",
        "--embed",
        "16",
        "--heads",
        "2",
        "--blocks",
        "1",
        "--hidden",
        "32",
    ];
    a.extend_from_slice(extra);
    tt(&a)
}

fn stderr(o: &std::process::Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

mod part_a;
mod part_b;
mod part_c;
