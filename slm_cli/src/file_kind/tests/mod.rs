use super::*;
use ferrum_core::{GgufBuilder, MetaValue};

fn file(tag: &str, bytes: &[u8]) -> String {
    let p = std::env::temp_dir().join(format!("ferrum_kind_{tag}_{}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    p.to_string_lossy().into_owned()
}

fn with_arch(arch: Option<&str>) -> Vec<u8> {
    let mut b = GgufBuilder::new();
    if let Some(a) = arch {
        b.meta("general.architecture", MetaValue::String(a.into()));
    }
    b.into_bytes()
}

mod part_a;
