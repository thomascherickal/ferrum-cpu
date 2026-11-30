use super::*;
use crate::token_file::{write_token_file, TokenFileMeta};

fn file(ids: &[u32], vocab: usize) -> TokenFile {
    let d = std::env::temp_dir().join(format!("ferrum_tsrc_{vocab}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let path = d.join("t.tok.gguf").to_str().unwrap().to_string();
    let meta = TokenFileMeta {
        vocab_size: vocab,
        eos_id: None,
        tokenizer_sha256: "x".into(),
    };
    write_token_file(&path, &meta, |s| s.push(ids)).unwrap();
    TokenFile::open(&path).unwrap()
}

#[test]
fn a_file_cuts_the_same_windows_as_the_slice_and_a_prefix_hides_the_rest() {
    let ids: Vec<u32> = (0..500).map(|i| (i * 7 % 301) as u32).collect();
    let mut f = file(&ids, 301);
    let mut s: &[u32] = &ids;
    assert_eq!(TokenSource::len(&f), TokenSource::len(&s));
    for (start, t) in [(0, 16), (100, 1), (483, 16), (499 - 8, 8)] {
        let (mut a, mut b, mut c, mut d) = (vec![], vec![], vec![], vec![]);
        f.cut(start, t, &mut a, &mut b).unwrap();
        s.cut(start, t, &mut c, &mut d).unwrap();
        assert_eq!((a, b), (c, d), "window {start}+{t}");
    }
    let p = Prefix {
        inner: &mut f,
        len: 400,
    };
    assert_eq!(p.len(), 400);
    // A window past the end of the file is an error, not a panic.
    let (mut a, mut b) = (vec![], vec![]);
    assert!(f.cut(495, 16, &mut a, &mut b).is_err());
}
