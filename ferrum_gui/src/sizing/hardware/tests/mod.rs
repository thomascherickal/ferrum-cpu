use super::*;
use std::fs;
use std::path::PathBuf;

fn gpu(name: &str, mb: Option<u64>) -> GpuInfo {
    GpuInfo {
        name: name.into(),
        memory_mb: mb,
        cores: None,
        used_by_ferrum: false,
    }
}

/// Unique scratch dir under the OS temp dir, removed on drop.
struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ferrum_hw_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
    fn put(&self, rel: &str, body: &str) {
        let f = self.0.join(rel);
        fs::create_dir_all(f.parent().unwrap()).unwrap();
        fs::write(f, body).unwrap();
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

mod part_a;
mod part_b;
