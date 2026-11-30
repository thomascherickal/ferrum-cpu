use super::*;

#[cfg(unix)]
use crate::runtime_export::test_support::fake;

use crate::runtime_export::test_support::{gguf, s, tmp, v};

#[cfg(unix)]
const LS: &str = r#"[{"modelKey":"ferrum/m","path":"ferrum/m/m.gguf"}]"#;

#[cfg(unix)]
const ZERO: std::time::Duration = std::time::Duration::ZERO;

#[cfg(unix)]
fn lms(dir: &Path, import: &str, ls: &str) -> PathBuf {
    std::fs::write(dir.join("ls.json"), LS).unwrap();
    fake(
        dir,
        "lms",
        &format!(
            "case \"$1\" in import) echo \"$@\" > {0}/args; {import};; ls) {ls};; esac",
            s(dir)
        ),
    )
}

mod part_a;
mod part_b;
mod part_c;
