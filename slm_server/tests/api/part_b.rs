use super::*;

#[tokio::test]
async fn generate_is_deterministic_and_honours_stop() {
    let r = router();
    let body = json!({"requests": [{"prompt": "the cat", "max_tokens": 20}]});
    let (_, a) = post(&r, "/v1/generate", body.clone()).await;
    let (_, b) = post(&r, "/v1/generate", body).await;
    assert_eq!(a, b);
    let text = a["results"][0]["text"].as_str().unwrap().to_string();
    assert_eq!(a["results"][0]["n_tokens"], 20);
    let stop: String = text.chars().skip(2).take(2).collect();
    let (_, c) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "the cat", "max_tokens": 20, "stop": [stop.clone()]}]}),
    )
    .await;
    let cut = c["results"][0]["text"].as_str().unwrap();
    assert!(!cut.contains(&stop) && text.starts_with(cut));
}

#[tokio::test]
async fn generate_defaults_and_sampling_fields() {
    let r = router();
    // Only `prompt`: max_tokens defaults to 64, greedy.
    let (s, v) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "the cat"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["results"][0]["n_tokens"], 64);
    // max_tokens 0 generates nothing.
    let (_, v) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "the", "max_tokens": 0}]}),
    )
    .await;
    assert_eq!(v["results"][0]["n_tokens"], 0);
    assert_eq!(v["results"][0]["text"], "");
    // Sampling: same seed reproduces, all fields accepted.
    let req = json!({"requests": [{"prompt": "the", "max_tokens": 12, "temperature": 0.8,
        "top_k": 5, "top_p": 0.9, "seed": 7}]});
    let (s, a) = post(&r, "/v1/generate", req.clone()).await;
    assert_eq!(s, StatusCode::OK, "{a}");
    let (_, b) = post(&r, "/v1/generate", req).await;
    assert_eq!(a, b);
    // Several requests in one batch come back in order.
    let (_, v) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "the cat", "max_tokens": 3}, {"prompt": "the dog", "max_tokens": 5}]}),
    )
    .await;
    assert_eq!(v["results"][0]["n_tokens"], 3);
    assert_eq!(v["results"][1]["n_tokens"], 5);
}
