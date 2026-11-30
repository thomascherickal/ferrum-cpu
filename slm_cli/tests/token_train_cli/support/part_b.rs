use super::*;

impl Env {
    /// A temp dir holding the corpus, a tokenizer (made by a first `train`) and the token file.
    pub(in super::super) fn new(tag: &str) -> Env {
        let dir = std::env::temp_dir().join(format!("ferrum_tok_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let env = Env(dir);
        std::fs::write(env.s("c.txt"), corpus()).unwrap();
        let (ok, out) = tt(&[
            &[
                "train",
                &env.s("c.txt"),
                &env.s("seed.gguf"),
                "--vocab",
                "300",
                "--epochs",
                "1",
                "--tokenizer",
                &env.s("tok.gguf"),
            ][..],
            &ARCH,
        ]
        .concat());
        assert!(ok, "{out}");
        let (ok, out) = tt(&[
            "tokenize",
            &env.s("c.txt"),
            "--tokenizer",
            &env.s("tok.gguf"),
            "--out",
            &env.s("c.tok.gguf"),
        ]);
        assert!(ok, "{out}");
        env
    }

    pub(in super::super) fn s(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }

    /// `train <input> <model>` with the tiny architecture and the shared tokenizer.
    pub(in super::super) fn train(
        &self,
        input: &str,
        model: &str,
        extra: &[&str],
    ) -> (bool, String) {
        let o = self.train_output(input, model, extra);
        (
            o.status.success(),
            String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr),
        )
    }

    /// The raw output of [`Env::train`], for tests that check the exit code.
    pub(in super::super) fn train_output(
        &self,
        input: &str,
        model: &str,
        extra: &[&str],
    ) -> std::process::Output {
        let (i, m, t) = (self.s(input), self.s(model), self.s("tok.gguf"));
        let mut a = vec![
            "train",
            &i,
            &m,
            "--tokenizer",
            &t,
            "--vocab",
            "300",
            "--seed",
            "7",
        ];
        a.extend(ARCH);
        a.extend(extra);
        Command::new(env!("CARGO_BIN_EXE_train_transformer"))
            .args(&a)
            .output()
            .unwrap()
    }

    /// Train both ways with the same flags and return the two model hashes.
    pub(in super::super) fn pair(&self, tag: &str, extra: &[&str]) -> (String, String) {
        let (a, b) = (format!("{tag}_text.gguf"), format!("{tag}_tok.gguf"));
        let (ok, out) = self.train("c.txt", &a, extra);
        assert!(ok, "{out}");
        let (ok, out) = self.train("c.tok.gguf", &b, extra);
        assert!(ok, "{out}");
        assert!(out.contains("streamed from disk"), "{out}");
        (sha(&self.s(&a)), sha(&self.s(&b)))
    }
}
