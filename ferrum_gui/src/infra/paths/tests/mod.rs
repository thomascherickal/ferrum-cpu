use super::*;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_gui_paths_{}_{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

mod part_a;
mod part_b;
