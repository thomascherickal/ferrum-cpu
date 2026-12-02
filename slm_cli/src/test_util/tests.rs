use super::{args, err, Tmp};

#[test]
fn test_util_parses_like_the_binary_and_cleans_up() {
    let a = args("eval", &["m.gguf", "t.txt", "--json", "o.json"]);
    assert_eq!(a.positional, ["m.gguf", "t.txt"]);
    assert_eq!(a.value("json"), Some("o.json"));
    assert_eq!(err::<()>(Err("boom".into())), "boom");
    let t = Tmp::new("selftest");
    let p = t.write("x.txt", "hi");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "hi");
    let dir = std::path::PathBuf::from(t.path(""));
    drop(t);
    assert!(!dir.exists(), "the scratch directory is removed on drop");
}
