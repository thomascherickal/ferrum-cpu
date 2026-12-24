use super::*;

#[test]
fn hf_and_kaggle_urls_reject_path_and_query_injection() {
    for bad in [
        "../secret",
        "a/../../b",
        "a?token=1",
        "a#frag",
        "user@evil.com",
        "a b",
        "a\nb",
        "a\x00b",
    ] {
        assert!(
            hf_resolve_url(HOSTS.hf, bad, "f.txt", "main").is_err(),
            "{bad:?}"
        );
        assert!(
            hf_resolve_url(HOSTS.hf, "o/n", bad, "main").is_err(),
            "{bad:?}"
        );
        assert!(
            hf_resolve_url(HOSTS.hf, "o/n", "f.txt", bad).is_err(),
            "{bad:?}"
        );
        assert!(
            kaggle_file_url(HOSTS.kaggle, bad, "f.csv").is_err(),
            "{bad:?}"
        );
        assert!(
            kaggle_file_url(HOSTS.kaggle, "o/d", bad).is_err(),
            "{bad:?}"
        );
    }
}
