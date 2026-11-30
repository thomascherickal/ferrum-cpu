use super::*;
use std::path::PathBuf;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_ds_auth_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
fn parse_kaggle_json_extracts_creds() {
    let c = parse_kaggle_json(r#"{"username":"alice","key":"deadbeef"}"#).unwrap();
    assert_eq!(c.username, "alice");
    assert_eq!(c.key, "deadbeef");
    assert!(parse_kaggle_json(r#"{"username":"alice"}"#).is_none());
    assert!(parse_kaggle_json(r#"{"username":"","key":"x"}"#).is_none());
    assert!(parse_kaggle_json("not json").is_none());
}

#[test]
fn base64_matches_known_vectors() {
    assert_eq!(base64_encode(b""), "");
    assert_eq!(base64_encode(b"f"), "Zg==");
    assert_eq!(base64_encode(b"fo"), "Zm8=");
    assert_eq!(base64_encode(b"foo"), "Zm9v");
    assert_eq!(base64_encode(b"foob"), "Zm9vYg==");
    assert_eq!(base64_encode(b"fooba"), "Zm9vYmE=");
    assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    assert_eq!(basic_auth_header("user", "pass"), "Basic dXNlcjpwYXNz");
}

#[test]
fn kaggle_credentials_come_from_the_environment_then_kaggle_json() {
    let creds = |u: &str, k: &str| {
        Some(KaggleCreds {
            username: u.into(),
            key: k.into(),
        })
    };
    let env = [("KAGGLE_USERNAME", "alice"), ("KAGGLE_KEY", "k1")];
    assert_eq!(kaggle_creds_from(lookup(&env)), creds("alice", "k1"));
    let d = scratch("kaggle_home");
    std::fs::create_dir_all(d.join(".kaggle")).unwrap();
    std::fs::write(
        d.join(".kaggle/kaggle.json"),
        r#"{"username":"bob","key":"k2"}"#,
    )
    .unwrap();
    let home = d.to_str().unwrap();
    assert_eq!(
        kaggle_creds_from(lookup(&[("HOME", home)])),
        creds("bob", "k2")
    );
    let empty = [
        ("KAGGLE_USERNAME", ""),
        ("KAGGLE_KEY", "k"),
        ("USERPROFILE", home),
    ];
    assert_eq!(kaggle_creds_from(lookup(&empty)), creds("bob", "k2"));
    assert_eq!(kaggle_creds_from(lookup(&[])), None);
    assert_eq!(
        kaggle_creds_from(lookup(&[("HOME", "/nonexistent-home")])),
        None
    );
    std::fs::remove_dir_all(&d).unwrap();
}
