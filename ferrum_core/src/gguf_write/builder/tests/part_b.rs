use super::*;

#[test]
fn write_creates_a_readable_file_atomically() {
    use crate::gguf::{Gguf, MetaValue};
    let path =
        std::env::temp_dir().join(format!("ferrum_builder_write_{}.gguf", std::process::id()));
    let p = path.to_str().unwrap();
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("x".into()));
    b.write(p).unwrap();
    let g = Gguf::from_path(p).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(g.architecture(), Some("x"));
    assert!(!std::path::Path::new(&format!("{p}.tmp")).exists());
}

#[test]
fn align_up_rounds_to_the_alignment_and_zero_means_unaligned() {
    use super::super::align_up;
    assert_eq!(align_up(7, 0), 7);
    assert_eq!(align_up(0, 32), 0);
    assert_eq!(align_up(33, 32), 64);
}
