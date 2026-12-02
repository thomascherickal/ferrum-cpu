use super::*;

/// The fuzz loop proper (runs in the memory-limited child).
pub(crate) fn fuzz_child() {
    let n: usize = std::env::var("FERRUM_FUZZ_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(150);
    let log = std::env::var("FERRUM_FUZZ_LOG").unwrap_or_default();
    let synth_bytes = synth::synth_llama();
    let flck_base = move || {
        let m = Gguf::parse(synth_bytes.clone())
            .unwrap()
            .load_llama_prec(None)
            .unwrap();
        LlamaTrainer::new(m).unwrap()
    };
    std::panic::set_hook(Box::new(|_| {}));
    let mut failures = Vec::new();
    for (name, seed) in seeds() {
        let mut r = Xs(0x9E37_79B9_7F4A_7C15 ^ name.len() as u64);
        for case in 0..n {
            let bytes = mutate(&seed, &mut r);
            if !log.is_empty() {
                let _ = std::fs::write(&log, format!("{name} case {case} len {}", bytes.len()));
                let _ = std::fs::write(format!("{log}.bin"), &bytes);
            }
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| exercise(&bytes, &flck_base))) {
                let msg = p
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                failures.push(format!("{name} case {case}: panic: {msg}"));
                if failures.len() >= 10 {
                    break;
                }
            }
        }
    }
    for s in state_strings() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| {
            if let Ok(t) = ByteBpeTokenizer::from_state(&s) {
                let _ = t.encode_docs("the cat <|endoftext|> sat");
                let _ = t.decode(&[0, 1, 2, 300, usize::MAX]);
            }
        })) {
            let msg = p.downcast_ref::<String>().cloned().unwrap_or_default();
            failures.push(format!("state {:?}: panic: {msg}", &s[..s.len().min(40)]));
        }
    }
    fuzz_text(n, &mut failures);
    if !failures.is_empty() {
        eprintln!("FUZZ FAILURES:\n{}", failures.join("\n"));
        std::process::exit(3);
    }
}
