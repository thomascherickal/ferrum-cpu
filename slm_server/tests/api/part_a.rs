use super::*;

#[tokio::test]
async fn health_and_info() {
    let r = router();
    let (s, v) = call(&r, "GET", "/health", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v, json!("ok"));
    let (s, v) = call(&r, "GET", "/v1/info", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v["context_len"], 8);
    assert_eq!(v["vocab"], reference().meta.output_dim);
    assert_eq!(v["tokenizer"], "bpe");
    assert_eq!(v["model_sha256"].as_str().unwrap().len(), 64);
    assert!(v["params"].as_u64().unwrap() > 0);
    assert!(v["quant"].is_string());
}

#[tokio::test]
async fn unknown_route_is_404_and_wrong_method_405_as_json() {
    let r = router();
    for (m, u, want) in [
        ("GET", "/nope", StatusCode::NOT_FOUND),
        ("POST", "/health", StatusCode::METHOD_NOT_ALLOWED),
        ("GET", "/v1/generate", StatusCode::METHOD_NOT_ALLOWED),
    ] {
        let (s, v) = call(&r, m, u, None).await;
        assert_eq!(s, want, "{m} {u}");
        assert!(v["error"].is_string(), "{m} {u}: {v}");
    }
}

#[tokio::test]
async fn invalid_sampling_params_are_400() {
    let r = router();
    for (field, val) in [
        ("temperature", json!(-1.0)),
        ("top_p", json!(0.0)),
        ("top_p", json!(1.5)),
    ] {
        let mut req = json!({"prompt": "the"});
        req[field] = val;
        let (s, v) = post(&r, "/v1/generate", json!({"requests": [req]})).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{field}");
        assert!(v["error"].as_str().unwrap().contains(field), "{v}");
    }
}

#[test]
fn app_rejects_unloadable_model_bytes() {
    let e = app(b"garbage".to_vec(), Limits::default()).err().unwrap();
    assert!(!e.is_empty());
}

#[tokio::test]
async fn loglikelihood_matches_library() {
    let r = router();
    let (s, v) = post(
        &r,
        "/v1/loglikelihood",
        json!({"requests": [
            {"context": "the cat sat on", "continuation": " the mat."},
            {"context": "the cat sat on", "continuation": " zebra"}
        ]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let res = v["results"].as_array().unwrap();
    assert_eq!(res.len(), 2);
    let want = reference().score("the cat sat on", " the mat.").unwrap();
    assert!((res[0]["logprob"].as_f64().unwrap() - want.logprob).abs() < 1e-6);
    assert_eq!(res[0]["n_tokens"], want.n_tokens);
    assert_eq!(res[0]["greedy"], want.greedy);
    assert!(res[0]["logprob"].as_f64().unwrap() > res[1]["logprob"].as_f64().unwrap());
}

#[tokio::test]
async fn long_rolling_text_is_scored_whole() {
    let r = router();
    let text = "the dog sat on the log. ".repeat(40);
    let (s, v) = post(
        &r,
        "/v1/loglikelihood_rolling",
        json!({"texts": [text.clone()]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let want = reference().score_rolling(&text).unwrap();
    assert_eq!(v["results"][0]["n_tokens"], want.n_tokens);
    assert!((v["results"][0]["logprob"].as_f64().unwrap() - want.logprob).abs() < 1e-6);
    assert!(want.n_tokens > 8 * 5);
}
