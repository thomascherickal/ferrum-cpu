use super::*;

/// About 2.5 KB: 40 documents over an 18-word vocabulary, from a fixed LCG.
pub(in super::super) fn corpus() -> String {
    let words: Vec<&str> =
        "the cat dog sat ran on a mat log hill and then it saw big small red old"
            .split(' ')
            .collect();
    let mut state = 4242u64;
    let mut next = move |n: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    (0..40)
        .map(|_| {
            let body: Vec<&str> = (0..8 + next(9)).map(|_| words[next(words.len())]).collect();
            format!("{}.", body.join(" "))
        })
        .collect::<Vec<_>>()
        .join(DOC_SEP)
}

pub(in super::super) struct Tmp(pub(in super::super) PathBuf);

impl Tmp {
    pub(in super::super) fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("ferrum_tok_train_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Tmp(d)
    }
    pub(in super::super) fn s(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tokenizer file, its parsed form, and a token file of the corpus made with it.
pub(in super::super) struct Fixture {
    pub(in super::super) dir: Tmp,
    pub(in super::super) tok: ByteBpeTokenizer,
    pub(in super::super) ids: Vec<u32>,
}
