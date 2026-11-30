use super::{stream_text_to_token_file, TempTokenFile, STREAM_CORPUS_THRESHOLD};
use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig};
use crate::slm::test_support::{ignore_progress, ignore_validation, t5_cfg};
use crate::slm::GenerativeSLM;
use crate::tokenizer::DOC_SEP;
use std::path::PathBuf;

struct DiskFixture {
    dir: PathBuf,
    corpus_path: PathBuf,
    corpus: String,
}

impl DiskFixture {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("ferrum_train_disk_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let corpus = (0..35)
            .map(|i| format!("the cat sat on mat {i}.\n\nthe dog ran to log {}.", i % 5))
            .collect::<Vec<_>>()
            .join(DOC_SEP);
        let corpus_path = dir.join("corpus.txt");
        std::fs::write(&corpus_path, &corpus).unwrap();
        Self {
            dir,
            corpus_path,
            corpus,
        }
    }
}

impl Drop for DiskFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn cfg() -> TransformerConfig {
    TransformerConfig {
        context_len: 8,
        batch_size: 4,
        vocab_size: 290,
        ..t5_cfg(2)
    }
}

mod part_a;
mod part_b;
