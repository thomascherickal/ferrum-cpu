use super::*;

#[test]
fn splits_are_stable_when_documents_are_appended() {
    let d = tmp("stable");
    let input = d.join("raw.txt");
    std::fs::write(&input, stories(300)).unwrap();
    prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        d.join("a").to_str().unwrap(),
    ]);
    std::fs::write(
        &input,
        stories(300)
            + "\n<|endoftext|>\n"
            + &(300..400)
                .map(|i| format!("New story {i}."))
                .collect::<Vec<_>>()
                .join("\n<|endoftext|>\n"),
    )
    .unwrap();
    prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        d.join("b").to_str().unwrap(),
    ]);
    for s in ["train", "val", "test"] {
        let before = docs(&d.join("a").join(format!("{s}.txt")));
        let after = docs(&d.join("b").join(format!("{s}.txt")));
        assert!(
            before.iter().all(|x| after.contains(x)),
            "{s}: a document changed split"
        );
    }
}

#[test]
fn prepare_cleans_bom_crlf_and_zero_width_and_dedups() {
    let d = tmp("clean");
    let input = d.join("raw.txt");
    std::fs::write(
        &input,
        "\u{FEFF}Hello\u{200B} world.\r\n<|endoftext|>\r\nHello world.\n<|endoftext|>\nBye  now.",
    )
    .unwrap();
    let out = d.join("out");
    let (ok, log) = prepare(&[
        "--input",
        input.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--dedup",
        "--val-frac",
        "0",
        "--test-frac",
        "0",
    ]);
    assert!(ok, "{log}");
    let train = docs(&out.join("train.txt"));
    assert_eq!(
        train,
        vec!["Hello world.".to_string(), "Bye now.".to_string()]
    );
    let m: serde_json::Value = serde_json::from_str(&read(&out.join("manifest.json"))).unwrap();
    assert_eq!(m["rejected"]["duplicate"], 1);
}
