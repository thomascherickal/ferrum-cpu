use super::*;

#[test]
fn tiny_model_over_http_matches_the_library_and_shuts_down_cleanly() {
    let mf = ModelFile::new("api");
    let reference = mf.reference();
    let (mut child, _err, addr) = spawn(&mf.path, &["--max-body", "4096"]);

    assert_eq!(http(&addr, "GET", "/health", ""), (200, "\"ok\"".into()));

    let (s, b) = http(&addr, "GET", "/v1/info", "");
    assert_eq!(s, 200);
    let info = json_of(&b);
    let sha: String = Sha256::digest(&mf.bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(info["model_sha256"], sha);
    assert_eq!(info["params"], reference.model.num_params());
    assert_eq!(info["context_len"], 16);
    assert_eq!(info["vocab"], 270);
    assert_eq!(info["quant"], "int8");
    assert_eq!(info["tokenizer"], "bpe");

    // loglikelihood: finite, equal to the library, and the likely continuation wins.
    let (s, v) = post(
        &addr,
        "/v1/loglikelihood",
        &json!({"requests": [
            {"context": "the cat sat on", "continuation": " the mat."},
            {"context": "the cat sat on", "continuation": " zebra"}]}),
    );
    assert_eq!(s, 200, "{v}");
    let r = v["results"].as_array().unwrap();
    let want = reference.score("the cat sat on", " the mat.").unwrap();
    let got = r[0]["logprob"].as_f64().unwrap();
    assert!(got.is_finite() && got < 0.0);
    assert!(
        (got - want.logprob).abs() < 1e-6,
        "{got} vs {}",
        want.logprob
    );
    assert_eq!(r[0]["n_tokens"], want.n_tokens);
    assert!(got > r[1]["logprob"].as_f64().unwrap());

    // rolling: a text longer than the context window, scored whole.
    let text = "the dog sat on the log. ".repeat(6);
    let (s, v) = post(
        &addr,
        "/v1/loglikelihood_rolling",
        &json!({"texts": [text.clone()]}),
    );
    assert_eq!(s, 200, "{v}");
    let want = reference.score_rolling(&text).unwrap();
    assert!(want.n_tokens > 16);
    let got = v["results"][0]["logprob"].as_f64().unwrap();
    assert!(got.is_finite() && (got - want.logprob).abs() < 1e-6);
    assert_eq!(v["results"][0]["n_tokens"], want.n_tokens);

    // generate: greedy equals the library; a sampled request with a seed equals it too.
    let (s, v) = post(
        &addr,
        "/v1/generate",
        &json!({"requests": [{"prompt": "the cat", "max_tokens": 20}]}),
    );
    assert_eq!(s, 200, "{v}");
    let want = reference
        .generate_tokens("the cat", 20, &[], &greedy(), &mut Rng::new(0))
        .unwrap();
    assert_eq!(v["results"][0]["text"], want.text);
    assert_eq!(v["results"][0]["n_tokens"], want.n_tokens);
    let sampled = SamplingParams {
        temperature: 0.8,
        top_k: 5,
        ..greedy()
    };
    let want = reference
        .generate_tokens("the cat", 15, &[], &sampled, &mut Rng::new(7))
        .unwrap();
    let (_, v) = post(
        &addr,
        "/v1/generate",
        &json!({"requests": [{"prompt": "the cat", "max_tokens": 15,
            "temperature": 0.8, "top_k": 5, "seed": 7}]}),
    );
    assert_eq!(v["results"][0]["text"], want.text);

    // Bad requests are errors with a JSON body, and the server keeps answering.
    let (s, b) = http(&addr, "POST", "/v1/generate", "{not json");
    assert_eq!(s, 400);
    assert!(json_of(&b)["error"].is_string());
    let huge = json!({"requests": [{"prompt": "x".repeat(8000)}]}).to_string();
    let (s, b) = http(&addr, "POST", "/v1/generate", &huge);
    assert_eq!(s, 413);
    assert!(json_of(&b)["error"].is_string());
    assert_eq!(http(&addr, "GET", "/health", "").0, 200);

    let status = sigint_and_wait(&mut child);
    assert_graceful(status);
}
