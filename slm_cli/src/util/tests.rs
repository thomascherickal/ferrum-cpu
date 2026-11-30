use super::*;

#[test]
fn time_seed_is_never_zero() {
    assert_eq!(fmt_err::<i32, &str>(Ok(1), "p"), Ok(1));
    assert_eq!(
        fmt_err::<i32, &str>(Err("boom"), "p"),
        Err("p: boom".into())
    );
    assert_eq!(err_str::<i32, &str>(Ok(1)), Ok(1));
    assert_eq!(err_str::<i32, &str>(Err("boom")), Err("boom".into()));
    // `| 1` keeps an RNG seeded from it away from the all-zero state.
    assert_eq!(time_seed() & 1, 1);
}

#[test]
fn read_corpus_returns_text_and_names_the_problem_otherwise() {
    let d = std::env::temp_dir().join(format!("ferrum_util_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let good = d.join("good.txt");
    std::fs::write(&good, "hello\n").unwrap();
    assert_eq!(read_corpus(good.to_str().unwrap()).unwrap(), "hello\n");
    let blank = d.join("blank.txt");
    std::fs::write(&blank, " \n\t\n").unwrap();
    let e = read_corpus(blank.to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.contains("is empty"), "{e}");
    let e = read_corpus(d.join("nope.txt").to_str().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("cannot read corpus "), "{e}");
    let multi = d.join("multi.txt");
    std::fs::write(&multi, "hello🌸world").unwrap();
    // Cut inside the 4-byte emoji: `read_corpus_prefix` truncates cleanly at the char boundary.
    assert_eq!(
        read_corpus_prefix(multi.to_str().unwrap(), 7).unwrap(),
        "hello"
    );
    assert_eq!(
        read_corpus_prefix(multi.to_str().unwrap(), 64).unwrap(),
        "hello🌸world"
    );
    assert!(read_corpus_prefix(d.join("nope.txt").to_str().unwrap(), 16)
        .unwrap_err()
        .to_string()
        .starts_with("cannot read corpus "));
    let _ = std::fs::remove_dir_all(&d);
}
