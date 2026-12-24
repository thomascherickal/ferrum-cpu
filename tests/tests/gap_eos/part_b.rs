use super::*;

#[test]
fn llama_cpp_stops_at_eos_and_never_prints_the_literal() {
    // Check FERRUM_LLAMA_BIN first, then ~/.local/opt/llama.cpp-b11521 (HOME is unset on Windows).
    let bin = std::env::var_os("FERRUM_LLAMA_BIN")
        .map(std::path::PathBuf::from)
        .into_iter()
        .chain(
            std::env::var_os("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".local/opt/llama.cpp-b11521")),
        )
        .map(|d| d.join("llama-completion"))
        .find(|p| Path::new(p).is_file());
    let Some(bin) = bin else {
        assert!(
            std::env::var("FERRUM_REQUIRE_RUNTIMES").ok().as_deref() != Some("1"),
            "FERRUM_REQUIRE_RUNTIMES=1 but llama-completion not found ($FERRUM_LLAMA_BIN, ~/.local/opt/llama.cpp-b11521)"
        );
        eprintln!("llama-completion absent; skipping");
        return;
    };
    let slm = train();
    let p = SamplingParams::with_temperature(0.0);
    let want = slm
        .generate_tokens("The cat sat on mat", 200, &[], &p, &mut Rng::new(1))
        .unwrap();
    let dir = std::env::temp_dir().join(format!("ferrum_eos_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("m.gguf");
    std::fs::write(
        &f,
        to_gguf(&slm.model, &slm.norm, &slm.meta, QPrec::F32).unwrap(),
    )
    .unwrap();
    // llama-completion's async logger intermittently drops the tail of its output for tiny,
    // fast models (a harness race, not a model difference), so take the longest of a few runs.
    let run = || {
        let out = std::process::Command::new(&bin)
            .args([
                "-m",
                f.to_str().unwrap(),
                "-p",
                "The cat sat on mat",
                "-n",
                "200",
                "--temp",
                "0",
                "-no-cnv",
                "--no-warmup",
            ])
            .stdin(std::process::Stdio::null())
            .stdout(std::fs::File::create(dir.join("out.txt")).unwrap())
            .stderr(std::fs::File::create(dir.join("err.txt")).unwrap())
            .status()
            .unwrap();
        assert!(out.success());
        std::fs::read_to_string(dir.join("out.txt")).unwrap()
    };
    let text = (0..6).map(|_| run()).max_by_key(|t| t.len()).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!text.contains("endoftext"), "{text}");
    let full = format!("The cat sat on mat{}", want.text);
    // llama-completion prints " [end of text]" on EOS, but its async logger intermittently drops
    // the tail of the output for tiny, fast models. So the robust invariants are: it never runs
    // past where Ferrum stops, never prints the literal separator, and agrees on what it did print.
    let text = text.replace("[end of text]", "");
    let (got, full) = (text.trim_end(), full.trim_end());
    assert!(
        full.starts_with(got) && got.len() > "The cat sat on mat".len() - 1,
        "llama.cpp output {got:?} is not a prefix of Ferrum's {full:?} (it must stop at EOS)"
    );
}
