//! No test here starts Ollama or LM Studio: every tool is a shell script in a temp dir, passed as
//! `bin` (the first place the lookup checks), or nothing is run at all.

use super::*;
use ferrum_core::{GenerativeSLM, GgufBuilder, MetaValue, Rng, TransformerConfig};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gui_rx_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A GGUF with just the header fields the export checks read.
fn header_gguf(dir: &Path, file: &str, arch: &str, ctx: u32) -> PathBuf {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String(arch.into()));
    b.meta("gpt2.context_length", MetaValue::U32(ctx));
    let p = dir.join(file);
    std::fs::write(&p, b.into_bytes()).unwrap();
    p
}

fn fake(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

fn s(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn ollama(model: &Path, bin: &Path) -> RuntimeParams {
    RuntimeParams {
        model_path: s(model),
        target: Target::Ollama,
        name: "ferrum-x".into(),
        repo: String::new(),
        bin: s(bin),
        modelfile_out: String::new(),
    }
}

fn lmstudio(model: &Path, bin: &Path) -> RuntimeParams {
    RuntimeParams {
        target: Target::Lmstudio,
        ..ollama(model, bin)
    }
}

const LS: &str = r#"[{"modelKey":"ferrum/m","path":"ferrum/m/m.gguf"}]"#;

fn lms(dir: &Path) -> PathBuf {
    std::fs::write(dir.join("ls.json"), LS).unwrap();
    fake(
        dir,
        "lms",
        &format!(
            "case \"$1\" in import) echo \"$@\" > {0}/args;; ls) cat {0}/ls.json;; esac",
            s(dir)
        ),
    )
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod validation;
