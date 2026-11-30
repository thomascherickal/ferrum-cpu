use super::*;

impl Env {
    /// Temp dir with the corpus written and `prepare`d into `prep/`.
    pub(in super::super) fn new(tag: &str) -> Env {
        let dir =
            std::env::temp_dir().join(format!("ferrum_tiny_e2e_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let env = Env { dir };
        std::fs::write(env.p("corpus.txt"), corpus()).unwrap();
        let out = run(&[
            "prepare",
            "--input",
            &env.s("corpus.txt"),
            "--out",
            &env.s("prep"),
            "--val-frac",
            "0.1",
            "--test-frac",
            "0.1",
        ]);
        assert!(out.contains("prepared"), "{out}");
        env
    }

    pub(in super::super) fn p(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    pub(in super::super) fn s(&self, name: &str) -> String {
        self.p(name).to_str().unwrap().to_string()
    }

    /// `train` on the prepared train split; returns stdout. `extra` follows the fixed flags
    /// (`--seed 7 --epochs 3`), so it can override them.
    pub(in super::super) fn train(&self, model: &str, extra: &[&str]) -> String {
        let (train, model) = (self.s("prep/train.txt"), self.s(model));
        let mut a = vec!["train", &train, &model];
        a.extend(ARCH);
        a.extend(["--seed", "7", "--epochs", "3"]);
        a.extend(extra);
        run(&a)
    }

    /// The standard BPE model (vocab 300, int8) as `name`.
    pub(in super::super) fn bpe(&self, name: &str) -> String {
        self.train(name, &["--vocab", "300"]);
        self.s(name)
    }

    pub(in super::super) fn eval_json(
        &self,
        model: &str,
        envs: &[(&str, &str)],
    ) -> serde_json::Value {
        let out = self.s("eval.json");
        let test = self.s("prep/test.txt");
        run_env(envs, &["eval", model, &test, "--json", &out]);
        serde_json::from_slice(&std::fs::read(out).unwrap()).unwrap()
    }
}

pub(in super::super) fn info_field(model: &str, key: &str) -> String {
    run(&["info", model])
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .unwrap_or_else(|| panic!("no {key} line"))
        .trim_start_matches([' ', ':'])
        .trim()
        .to_string()
}

pub(in super::super) fn generate(model: &str, extra: &[&str]) -> String {
    let mut a = vec!["generate", model, "the cat"];
    a.extend(extra);
    run(&a)
}

pub(in super::super) fn perplexity(j: &serde_json::Value) -> f64 {
    j["perplexity"].as_f64().unwrap()
}
