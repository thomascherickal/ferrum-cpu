use super::*;

impl Fixture {
    pub(in super::super) fn new(tag: &str) -> Fixture {
        let dir = Tmp::new(tag);
        let text = corpus();
        let tok = ByteBpeTokenizer::train_with_docs(&text, 300).unwrap();
        std::fs::write(dir.s("tok.gguf"), tok.to_gguf_bytes()).unwrap();
        let ids: Vec<u32> = tok.encode_docs(&text).iter().map(|&i| i as u32).collect();
        let f = Fixture { dir, tok, ids };
        f.write_tokens("t.tok.gguf", &f.ids);
        f
    }

    pub(in super::super) fn write_tokens(&self, name: &str, ids: &[u32]) {
        let meta = TokenFileMeta {
            vocab_size: self.tok.vocab_size(),
            eos_id: self.tok.eos_id().map(|e| e as u32),
            tokenizer_sha256: "test".into(),
        };
        write_token_file(&self.dir.s(name), &meta, |s| s.push(ids)).unwrap();
    }

    pub(in super::super) fn cfg(&self, epochs: usize) -> TransformerConfig {
        TransformerConfig {
            context_len: 16,
            embed_dim: 16,
            num_heads: 2,
            num_blocks: 2,
            hidden_dim: 32,
            epochs,
            batch_size: 8,
            vocab_size: 300,
            tokenizer_path: self.dir.s("tok.gguf"),
            ..TransformerConfig::default()
        }
    }

    pub(in super::super) fn open(&self, name: &str) -> TokenFile {
        TokenFile::open(&self.dir.s(name)).unwrap()
    }

    /// Model bytes trained in memory from the corpus text, and streamed from the token file.
    pub(in super::super) fn both(
        &self,
        cfg: &TransformerConfig,
        threads: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        let saved = |m: GenerativeSLM, name: &str| {
            m.save(&self.dir.s(name)).unwrap();
            std::fs::read(self.dir.s(name)).unwrap()
        };
        let mut epochs_mem = Vec::new();
        let mem = GenerativeSLM::train_transformer_config_threaded(
            &corpus(),
            cfg,
            threads,
            &mut Rng::new(11),
            |ep, loss| epochs_mem.push((ep, loss.to_bits())),
        )
        .unwrap();
        let mut file = self.open("t.tok.gguf");
        let mut epochs_file = Vec::new();
        let streamed = GenerativeSLM::train_transformer_tokens(
            &mut file,
            &self.tok,
            cfg,
            threads,
            &mut Rng::new(11),
            |ep, loss| epochs_file.push((ep, loss.to_bits())),
        )
        .unwrap();
        assert_eq!(epochs_mem, epochs_file, "per-epoch losses differ");
        // Streaming holds one window of ids, never the corpus.
        assert_eq!(file.buffered_bytes(), (cfg.context_len + 1) * 2);
        (saved(mem, "mem.gguf"), saved(streamed, "file.gguf"))
    }
}
