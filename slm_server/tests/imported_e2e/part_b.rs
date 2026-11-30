use super::*;

#[test]
fn tiny_llama_over_http_matches_the_library() {
    let bytes = tiny_llama_bos_eos();
    let f = File::new("f32", &bytes);
    let r = Reference::new(&f.0, None);
    assert_eq!(
        (r.tok.bos(), r.tok.eos()),
        (Some(BOS as usize), Some(EOS as usize))
    );
    let (mut child, _err, addr) = spawn(&f.0, &["--quant", "f32"]);

    let (s, info) = http(&addr, "GET", "/v1/info", "");
    let info: Value = serde_json::from_str(&info).unwrap();
    assert_eq!(s, 200);
    let sha: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        info,
        json!({"params": 1832, "context_len": 16, "vocab": 32, "quant": "f32",
               "tokenizer": "bpe", "model_sha256": sha})
    );

    // Greedy and seeded sampling, with max_tokens and the context cap.
    let sampled = SamplingParams {
        temperature: 0.9,
        top_k: 8,
        top_p: 0.95,
        repetition_penalty: 1.2,
        ..SamplingParams::default()
    };
    let got = results(
        &addr,
        "/v1/generate",
        json!({"requests": [
            {"prompt": "ab", "max_tokens": 6},
            {"prompt": "the", "max_tokens": 99},
            {"prompt": "ab", "max_tokens": 8, "temperature": 0.9, "top_k": 8, "top_p": 0.95,
             "repetition_penalty": 1.2, "seed": 5},
        ]}),
    );
    assert_eq!(got[0], r.generate("ab", 6, &greedy(), 0));
    assert_eq!(got[1], r.generate("the", 99, &greedy(), 0));
    assert_eq!(got[2], r.generate("ab", 8, &sampled, 5));
    assert!(
        got[1]["n_tokens"].as_u64().unwrap() <= 12,
        "context 16 minus BOS + 3"
    );

    // A stop string cuts the text where it first appears.
    let free = r.generate("ab", 10, &greedy(), 0);
    let text = free["text"].as_str().unwrap();
    let ch = text
        .chars()
        .nth(1)
        .expect("the tiny model generates at least two characters");
    let cut = text.find(ch).unwrap();
    let got = results(
        &addr,
        "/v1/generate",
        json!({"requests": [{"prompt": "ab", "max_tokens": 10, "stop": [ch.to_string()]}]}),
    );
    assert_eq!(got[0]["text"], text[..cut]);
    assert!(got[0]["n_tokens"].as_u64() < free["n_tokens"].as_u64());

    // Loglikelihoods, BOS first; the long text spans several context windows.
    let long = "abcdefghij".repeat(4);
    let got = results(
        &addr,
        "/v1/loglikelihood_rolling",
        json!({"texts": ["abc", long, ""]}),
    );
    same_scores(&got, &[r.rolling("abc"), r.rolling(&long), r.rolling("")]);
    assert_eq!(got[1]["n_tokens"], 40);
    let got = results(
        &addr,
        "/v1/loglikelihood",
        json!({"requests": [{"context": "ab", "continuation": "cd"},
                            {"context": "", "continuation": "abc"}]}),
    );
    assert_eq!(
        got,
        [r.loglikelihood("ab", "cd"), r.loglikelihood("", "abc")]
    );

    // A prompt longer than the context is cut from the left, not refused, and the rest of
    // the batch is untouched.
    let long = "abcdefghijklmnopqrstuvwxyz".repeat(2);
    let got = results(
        &addr,
        "/v1/generate",
        json!({"requests": [{"prompt": long, "max_tokens": 4}, {"prompt": "ab", "max_tokens": 3}]}),
    );
    assert_eq!(got[0], r.generate(&long, 4, &greedy(), 0));
    assert_eq!(got[1], r.generate("ab", 3, &greedy(), 0));
    assert_graceful(sigint_and_wait(&mut child));
}
