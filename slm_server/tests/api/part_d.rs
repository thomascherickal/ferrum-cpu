use super::*;

/// D24: unknown fields (at the body and request level, on every POST route) and empty stop
/// strings are a 400 that names the problem.
#[tokio::test]
async fn unknown_fields_and_empty_stop_are_400() {
    let r = router();
    for (uri, body, needle) in [
        (
            "/v1/generate",
            json!({"requests": [{"prompt": "x", "unknown": 1}]}),
            "unknown",
        ),
        ("/v1/generate", json!({"requests": [], "extra": 1}), "extra"),
        (
            "/v1/loglikelihood",
            json!({"requests": [{"context": "a", "continuation": "b", "k": 1}]}),
            "`k`",
        ),
        (
            "/v1/loglikelihood",
            json!({"requests": [], "bogus": true}),
            "bogus",
        ),
        (
            "/v1/loglikelihood_rolling",
            json!({"texts": [], "bogus": true}),
            "bogus",
        ),
        (
            "/v1/generate",
            json!({"requests": [{"prompt": "x", "stop": [""]}]}),
            "empty stop",
        ),
    ] {
        let (s, v) = post(&r, uri, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{uri} {v}");
        assert!(v["error"].as_str().unwrap().contains(needle), "{uri} {v}");
    }
}

#[tokio::test]
async fn empty_batch_is_ok() {
    let r = router();
    for (uri, body) in [
        ("/v1/loglikelihood", json!({"requests": []})),
        ("/v1/loglikelihood_rolling", json!({"texts": []})),
        ("/v1/generate", json!({"requests": []})),
    ] {
        let (s, v) = post(&r, uri, body).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        assert_eq!(v, json!({"results": []}), "{uri}");
    }
}

#[tokio::test]
async fn bad_json_is_400() {
    let r = router();
    // missing field
    let (s, v) = post(
        &r,
        "/v1/loglikelihood",
        json!({"requests": [{"context": "x"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
    assert!(v["error"].is_string());
    for (uri, body) in [
        ("/v1/loglikelihood_rolling", json!({"nope": []})),
        ("/v1/generate", json!({"requests": [{"max_tokens": 3}]})),
        (
            "/v1/generate",
            json!({"requests": [{"prompt": "x", "max_tokens": -1}]}),
        ),
    ] {
        assert_eq!(
            post(&r, uri, body).await.0,
            StatusCode::BAD_REQUEST,
            "{uri}"
        );
    }
    // syntactically invalid JSON
    let req = Request::builder()
        .method("POST")
        .uri("/v1/generate")
        .header("content-type", "application/json")
        .body(Body::from("{not json"))
        .unwrap();
    assert_eq!(send(&r, req).await.0, StatusCode::BAD_REQUEST);
    // missing content-type (axum would say 415)
    let req = Request::builder()
        .method("POST")
        .uri("/v1/generate")
        .body(Body::from(r#"{"requests":[]}"#))
        .unwrap();
    assert_eq!(send(&r, req).await.0, StatusCode::BAD_REQUEST);
}
