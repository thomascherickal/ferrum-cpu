use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig};
use crate::slm::test_support::{ignore_progress, ignore_validation, t5_cfg};
use crate::slm::GenerativeSLM;
use crate::token_file::{write_token_file, TokenFile, TokenFileMeta};
use crate::tokenizer::{ByteBpeTokenizer, DOC_SEP};

/// A tokenizer, a token file of a small document corpus made with it, and the directory.
struct Fixture {
    dir: std::path::PathBuf,
    tok: ByteBpeTokenizer,
    ids: Vec<u32>,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("ferrum_train_tokens_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let text = (0..30)
            .map(|i| format!("the cat sat on mat {i}. the dog ran to the log {}.", i % 5))
            .collect::<Vec<_>>()
            .join(DOC_SEP);
        let tok = ByteBpeTokenizer::train_with_docs(&text, 290).unwrap();
        let ids = tok.encode_docs(&text).iter().map(|&i| i as u32).collect();
        let f = Fixture { dir, tok, ids };
        f.write("t.tok.gguf", &f.ids);
        f
    }

    fn path(&self, name: &str) -> String {
        self.dir.join(name).to_str().unwrap().to_string()
    }

    fn write(&self, name: &str, ids: &[u32]) {
        let meta = TokenFileMeta {
            vocab_size: self.tok.vocab_size(),
            eos_id: self.tok.eos_id().map(|e| e as u32),
            tokenizer_sha256: "test".into(),
        };
        write_token_file(&self.path(name), &meta, |s| s.push(ids)).unwrap();
    }

    fn open(&self, name: &str) -> TokenFile {
        TokenFile::open(&self.path(name)).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn cfg() -> TransformerConfig {
    TransformerConfig {
        context_len: 8,
        batch_size: 4,
        ..t5_cfg(2)
    }
}

mod part_a;
mod part_b;
