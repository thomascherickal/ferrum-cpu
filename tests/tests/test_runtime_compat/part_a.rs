use super::*;

#[test]
fn tokenizer_matches_llama_cpp() {
    let Some(dir) = llama_dir() else { return };
    let slm = tiny_model();
    let work = tmp("tok");
    let f = work.join("m.gguf");
    std::fs::write(&f, slm.to_bytes().unwrap()).unwrap();
    let strings = [
        "The cat sat on the mat.",
        "It's isn't we'll they've I'm",
        "year 2024, 1234567 and 3.14",
        "wait...  what?!  ok;;  fine",
        "two  spaces   and\nnewlines\n\nhere",
        "héllo wörld — ünïcode ☃",
        "unassigned \u{378}\u{379}!! and \u{378} x",
        "a<|endoftext|>b",
        "<|endoftext|>",
        "",
    ];
    for s in strings {
        let want = slm.encode_text(s).unwrap();
        let out = std::process::Command::new(dir.join("llama-tokenize"))
            .args(["-m", f.to_str().unwrap(), "-p", s, "--ids", "--log-disable"])
            .output()
            .unwrap();
        assert!(
            out.status.success() || s.is_empty(),
            "llama-tokenize failed for {s:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let txt = String::from_utf8_lossy(&out.stdout);
        let got: Vec<usize> = txt
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .filter_map(|t| t.trim().parse().ok())
            .collect();
        assert_eq!(
            got, want,
            "tokenization of {s:?} differs (llama.cpp printed {txt:?})"
        );
    }
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn llama_cpp_greedy_matches_ferrum_f32() {
    let Some(dir) = llama_dir() else { return };
    let slm = tiny_model();
    let work = tmp("f32");
    let f = work.join("m.gguf");
    std::fs::write(&f, slm.to_bytes().unwrap()).unwrap();
    let prompt = "The cat sat";
    let want = slm
        .generate_tokens(prompt, 16, &[], &greedy(), &mut Rng::new(1))
        .unwrap();
    let got = llama_complete(&dir, &f, prompt, 16);
    assert_prefix_compatible(&got, &want.text);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn llama_cpp_runs_q8_0_and_q4_0() {
    let Some(dir) = llama_dir() else { return };
    let slm = tiny_model();
    let work = tmp("quant");
    let (q8, q4) = (work.join("q8.gguf"), work.join("q4.gguf"));
    std::fs::write(&q8, slm.to_bytes_quantized().unwrap()).unwrap();
    std::fs::write(&q4, slm.to_bytes_quantized_int4().unwrap()).unwrap();
    let prompt = "The cat sat";
    // Q8_0: llama.cpp quantizes activations in its matmuls, which can flip near-ties late in a
    // tiny model, so equality is asserted on the first 8 tokens only.
    let reloaded = GenerativeSLM::from_bytes(&std::fs::read(&q8).unwrap()).unwrap();
    let want = reloaded
        .generate_tokens(prompt, 8, &[], &greedy(), &mut Rng::new(1))
        .unwrap();
    assert_prefix_compatible(&llama_complete(&dir, &q8, prompt, 8), &want.text);
    // Q4_0: llama.cpp must load it and generate.
    assert!(!llama_complete(&dir, &q4, prompt, 16).trim().is_empty());
    let _ = std::fs::remove_dir_all(&work);
}
