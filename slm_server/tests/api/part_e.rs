use super::*;

#[tokio::test]
async fn limits_are_enforced() {
    let r = router_with(Limits {
        max_batch: 2,
        max_chars: 50,
        max_body: 1024,
        max_tokens: 40,
        ..Limits::default()
    });
    let rolling = "/v1/loglikelihood_rolling";
    let (s, v) = post(&r, rolling, json!({"texts": ["a", "b", "c"]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("max_batch"));
    // exactly at the limits is fine
    let (s, _) = post(&r, rolling, json!({"texts": ["a", "x".repeat(50)]})).await;
    assert_eq!(s, StatusCode::OK);
    let (s, v) = post(&r, rolling, json!({"texts": ["x".repeat(51)]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("max_chars"));
    let (s, v) = post(&r, rolling, json!({"texts": ["y".repeat(2000)]})).await;
    assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    assert!(v["error"].is_string());
    // loglikelihood: batch and context+continuation length
    let ll = |n: usize| json!({"requests": (0..n).map(|_| json!({"context": "a", "continuation": "b"})).collect::<Vec<_>>()});
    assert_eq!(
        post(&r, "/v1/loglikelihood", ll(3)).await.0,
        StatusCode::BAD_REQUEST
    );
    let split = json!({"requests": [{"context": "c".repeat(30), "continuation": "d".repeat(30)}]});
    assert_eq!(
        post(&r, "/v1/loglikelihood", split).await.0,
        StatusCode::BAD_REQUEST
    );
    // generate: batch, prompt length, max_tokens
    let gen = |n: usize| json!({"requests": (0..n).map(|_| json!({"prompt": "a", "max_tokens": 1})).collect::<Vec<_>>()});
    assert_eq!(
        post(&r, "/v1/generate", gen(3)).await.0,
        StatusCode::BAD_REQUEST
    );
    let long = json!({"requests": [{"prompt": "p".repeat(51)}]});
    assert_eq!(
        post(&r, "/v1/generate", long).await.0,
        StatusCode::BAD_REQUEST
    );
    let (s, v) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "a", "max_tokens": 41}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("max_tokens"));
    let (s, _) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "a", "max_tokens": 40}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    // ... and the server still answers afterwards
    assert_eq!(call(&r, "GET", "/health", None).await.0, StatusCode::OK);
}

#[tokio::test]
async fn model_error_is_422_and_server_survives() {
    let r = char_router();
    let (s, v) = post(&r, "/v1/loglikelihood_rolling", json!({"texts": ["xyz"]})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert!(v["error"].as_str().unwrap().contains("vocabulary"));
    // the same 422 on the other two routes
    let (s, _) = post(
        &r,
        "/v1/loglikelihood",
        json!({"requests": [{"context": "abc", "continuation": "xyz"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    let (s, _) = post(&r, "/v1/generate", json!({"requests": [{"prompt": "xyz"}]})).await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    // server survives
    let (s, _) = post(&r, "/v1/loglikelihood_rolling", json!({"texts": ["abc"]})).await;
    assert_eq!(s, StatusCode::OK);
    let (s, v) = post(
        &r,
        "/v1/generate",
        json!({"requests": [{"prompt": "abc", "max_tokens": 4}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
}
