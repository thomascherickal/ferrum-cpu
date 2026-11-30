use super::*;

#[test]
fn cli_generate_accepts_sampling_knobs() {
    let knobs = [
        "--top-k",
        "5",
        "--top-p",
        "0.9",
        "--repetition-penalty",
        "1.2",
        "--gen-seed",
        "3",
        "--temp",
        "0.8",
    ];
    let a = generate(&knobs);
    let b = generate(&knobs);
    assert_eq!(a, b);
    assert!(a.starts_with("the cat"));
    // The knobs reach the sampler on the streaming path as well.
    let mut s = knobs.to_vec();
    s.push("--stream");
    assert_eq!(generate(&s), a);
    // top-k 1 is greedy whatever the temperature.
    let k1 = generate(&[
        "--top-k",
        "1",
        "--temp",
        "1.5",
        "--gen-seed",
        "9",
        "--chars",
        "30",
    ]);
    let greedy = generate(&["--chars", "30"]);
    assert_eq!(k1, greedy);
}

#[test]
fn cli_run_accepts_the_new_flags() {
    let m = tiny_model();
    let c = scratch().join("bpe.txt");
    let o = bin()
        .args(["run", c.to_str().unwrap(), m.to_str().unwrap(), "the cat"])
        .args(["--temp", "0", "--max-tokens", "6", "--stop", "#none#"])
        .output()
        .unwrap();
    let text = out(o);
    assert!(text.contains("\nthe cat"), "{text:?}");
}

#[test]
fn cli_generate_short_seed_on_char_level_is_left_padded() {
    let m = train("chars", &"abcabcabc ".repeat(40), "0", "2");
    // Plain path: a seed shorter than the context window is accepted.
    let o = generate_on(&m, "ab", &["--chars", "5"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(out(o).starts_with("ab"));
    // Token path: any prompt length is fine.
    let text = out(generate_on(&m, "ab", &["--max-tokens", "5"]));
    assert!(text.starts_with("ab"), "{text:?}");
    assert!(text.trim_end().chars().count() <= 2 + 5, "{text:?}");
}

#[test]
fn cli_generate_stops_at_end_of_document() {
    let corpus = "the cat sat.<|endoftext|>the dog ran.<|endoftext|>".repeat(60);
    let m = train("docs", &corpus, "280", "40");
    let text = out(generate_on(&m, "the", &["--chars", "3000"]));
    assert!(text.starts_with("the"), "{text:?}");
    assert!(
        text.trim_end().chars().count() < 3000,
        "generation ignored EOS: {} chars",
        text.len()
    );
}

#[test]
fn info_reports_params_and_int4() {
    let (m, o) = train_quant("q4", &["--quant", "int4"], &[]);
    let stdout = String::from_utf8_lossy(&o.stdout).to_string();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(stdout.contains("(int4 GGUF)"), "{stdout}");
    let text = info(&m);
    assert!(text.contains("GGUF v3 (gpt2, int4)"), "{text}");
    // ctx 8, embed 16, hidden 32, 1 block, untied head, no biases on the head:
    // tok V*16 + pos 8*16 + block (4*(16*16+16) + 4*16 + 16*32+32 + 32*16+16) + lnf 2*16 + head 16*V
    let v: usize = line(&text, "Output dim").parse().unwrap();
    let block = 4 * (16 * 16 + 16) + 4 * 16 + (16 * 32 + 32) + (32 * 16 + 16);
    let want = v * 16 + 8 * 16 + block + 2 * 16 + 16 * v;
    assert_eq!(line(&text, "Params    "), want.to_string(), "{text}");
}
