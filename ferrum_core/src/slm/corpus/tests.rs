use super::*;
use crate::slm::config::TransformerConfig;
use crate::slm::corpus::tokenize_for_lm_cfg;

#[test]
fn corpus_ids_are_held_as_u32_at_half_the_memory_and_match_the_public_api() {
    let corpus = "the cat sat on the mat. ".repeat(40);
    // Character level: same ids as the public `tokenize_corpus`.
    let c = super::tokenize_for_lm(&corpus, 8, 0).unwrap();
    let (_, wide) = super::tokenize_corpus(&corpus, 8).unwrap();
    assert!(c
        .tokens
        .iter()
        .map(|&t| t as usize)
        .eq(wide.iter().copied()));
    // BPE: exactly the tokenizer's ids, in `len * 4` bytes with no spare capacity.
    let b = super::tokenize_for_lm(&corpus, 8, 300).unwrap();
    let tok = crate::tokenizer::ByteBpeTokenizer::from_state(&b.tokenizer_state).unwrap();
    assert!(b
        .tokens
        .iter()
        .map(|&t| t as usize)
        .eq(tok.encode_docs(&corpus)));
    for t in [&c.tokens, &b.tokens] {
        assert_eq!(t.capacity(), t.len());
        assert_eq!(
            std::mem::size_of_val(&t[..]) * 2,
            t.len() * std::mem::size_of::<usize>()
        );
    }
}

#[test]
fn a_bare_tokenizer_filename_is_created_in_the_working_directory_and_reused() {
    let path = format!("ferrum_corpus_tok_{}.gguf", std::process::id());
    let cfg = TransformerConfig {
        context_len: 8,
        vocab_size: 300,
        tokenizer_path: path.clone(),
        ..TransformerConfig::default()
    };
    let corpus = "the cat sat on the mat. ".repeat(30);
    let first = tokenize_for_lm_cfg(&corpus, &cfg);
    let created = std::path::Path::new(&path).exists();
    let again = tokenize_for_lm_cfg(&corpus, &cfg);
    let _ = std::fs::remove_file(&path);
    assert!(created);
    assert_eq!(first.unwrap().tokens, again.unwrap().tokens);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn narrow_ids_rejects_overflow() {
    assert!(narrow_ids(vec![usize::MAX]).is_err());
}
