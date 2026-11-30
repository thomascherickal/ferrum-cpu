use super::*;

#[test]
fn default_int8_is_reported_and_matches_the_library_at_int8() {
    let f = File::new("int8", &tiny_llama(&[]));
    let r = Reference::new(&f.0, Some(QKind::Int8));
    let (mut child, _err, addr) = spawn(&f.0, &["--force"]);
    let (_, info) = http(&addr, "GET", "/v1/info", "");
    let info: Value = serde_json::from_str(&info).unwrap();
    assert_eq!(info["quant"], "int8");
    let got = results(
        &addr,
        "/v1/generate",
        json!({"requests": [{"prompt": "abc", "max_tokens": 5}]}),
    );
    assert_eq!(got[0], r.generate("abc", 5, &greedy(), 0));
    // No BOS in this file: the first token is not scored.
    let got = results(
        &addr,
        "/v1/loglikelihood_rolling",
        json!({"texts": ["abc"]}),
    );
    same_scores(&got, &[r.rolling("abc")]);
    assert_eq!(got[0]["n_tokens"], 2);
    assert_graceful(sigint_and_wait(&mut child));
}

#[test]
fn unservable_files_and_bad_flags_are_refused_at_startup() {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("phi3".into()));
    let phi = File::new("phi3", &b.into_bytes());
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String("llama".into()));
    let notok = File::new("notok", &b.into_bytes());
    let llama = File::new("flags", &tiny_llama(&[]));
    for (path, extra, want) in [
        (&phi.0, vec![], "architecture 'phi3' is not supported"),
        (&notok.0, vec![], "has no tokenizer"),
        (
            &llama.0,
            vec!["--quant", "fp8"],
            "--quant must be int4|int8|f32 (got 'fp8')",
        ),
    ] {
        let o = Command::new(BIN)
            .arg("--model")
            .arg(path)
            .args(&extra)
            .args(["--port", "0"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(1), "{err}");
        assert!(err.contains(want), "{err}");
    }
}

/// The real SmolLM2-135M (Q8_0, `add_bos_token = false` but a BOS id): greedy generation and
/// both loglikelihoods equal the library at the default int8. Opt-in via `FERRUM_TEST_SMOLLM2=1`
/// so instrumented coverage runs do not execute 135M-parameter forward passes.
#[test]
fn smollm2_135m_over_http_matches_the_library_when_present() {
    let path = Path::new(DEV).join("models/smollm2-135m-q8_0.gguf");
    if std::env::var("FERRUM_TEST_SMOLLM2").as_deref() != Ok("1") || !path.is_file() {
        eprintln!(
            "SKIPPED smollm2_135m_over_http_matches_the_library_when_present: {} (set FERRUM_TEST_SMOLLM2=1)",
            path.display()
        );
        return;
    }
    let r = Reference::new(&path, Some(QKind::Int8));
    assert!(r.tok.prefix_bos().is_none() && r.tok.bos().is_some());
    let (mut child, _err, addr) = spawn(&path, &[]);
    let got = results(
        &addr,
        "/v1/generate",
        json!({"requests": [{"prompt": "Hello, my name is", "max_tokens": 8}]}),
    );
    assert_eq!(got[0], r.generate("Hello, my name is", 8, &greedy(), 0));
    let generated = got[0].clone();
    let text = "The capital of France is Paris.";
    let got = results(&addr, "/v1/loglikelihood_rolling", json!({"texts": [text]}));
    same_scores(&got, &[r.rolling(text)]);
    let rolling = got[0].clone();
    let got = results(
        &addr,
        "/v1/loglikelihood",
        json!({"requests": [{"context": "The capital of France is", "continuation": " Paris"}]}),
    );
    same_scores(
        &got,
        &[r.loglikelihood("The capital of France is", " Paris")],
    );
    eprintln!(
        "smollm2: generate {generated} / rolling {rolling} / loglikelihood {}",
        got[0]
    );
    assert_graceful(sigint_and_wait(&mut child));
}
