use super::*;

#[test]
fn a_download_sends_its_credentials_and_lands_in_the_folder() {
    use crate::test_support::http_server;
    let d = scratch("dl");
    let (url, rx) = http_server("200 OK", b"corpus".to_vec(), 3);
    let kaggle = KaggleCreds {
        username: "user".into(),
        key: "pass".into(),
    };
    let dest = d.join("deep/er/a.txt");
    assert_eq!(
        download_to_file(&url, Some(&kaggle), None, &dest, &mut Progress::silent()).unwrap(),
        6
    );
    assert_eq!(std::fs::read(&dest).unwrap(), b"corpus");
    let sent = rx.recv().unwrap().to_lowercase();
    assert!(sent.contains("authorization: basic dxnlcjpwyxnz"), "{sent}");
    download_to_file(
        &url,
        None,
        Some("tok"),
        &d.join("b.txt"),
        &mut Progress::silent(),
    )
    .unwrap();
    assert!(rx
        .recv()
        .unwrap()
        .to_lowercase()
        .contains("authorization: bearer tok"));
    download_to_file(
        &url,
        None,
        Some(""),
        &d.join("c.txt"),
        &mut Progress::silent(),
    )
    .unwrap();
    assert!(!rx.recv().unwrap().to_lowercase().contains("authorization"));
    std::fs::remove_dir_all(&d).unwrap();
}
