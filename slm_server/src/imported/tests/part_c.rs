use super::*;

#[test]
fn chat_wraps_the_prompt_in_the_template_and_raw_stays_the_default() {
    let m = imported(&llama::tiny_llama_chatml());
    assert_eq!(m.chat, Some(ChatFormat::ChatMl));
    // The library side, as run-gguf builds it: BOS + the rendered turn; EOS and
    // <|im_end|> stop and are dropped.
    let mut prompt = vec![llama::BOS as usize];
    prompt.extend(chat_format::encode_segments(
        &m.tok,
        &chat_format::render(ChatFormat::ChatMl, "ab"),
    ));
    assert_eq!(prompt[1], llama::IM_START as usize, "{prompt:?}");
    assert!(prompt.contains(&(llama::IM_END as usize)), "{prompt:?}");
    let stops = [llama::EOS as usize, llama::IM_END as usize];
    let params = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let mut want = m
        .model
        .generate(&prompt, 6, &params, &stops, &mut Rng::new(0))
        .unwrap();
    want.retain(|&t| !stops.contains(&t));
    let chat = GenRequest {
        chat: true,
        ..req("ab", 6, &[])
    };
    let g = m.generate(&chat).unwrap();
    assert_eq!(g.n_tokens, want.len());
    assert_eq!(
        g.text,
        continuation_text(&m.tok, *prompt.last().unwrap(), &want)
    );
    // Without the field the same file is a raw completion: BOS + the prompt only.
    let mut raw_ids = vec![llama::BOS as usize];
    raw_ids.extend(m.tok.encode("ab"));
    let mut raw = m
        .model
        .generate(
            &raw_ids,
            6,
            &params,
            &[llama::EOS as usize],
            &mut Rng::new(0),
        )
        .unwrap();
    raw.retain(|&t| t != llama::EOS as usize);
    let got = m.generate(&req("ab", 6, &[])).unwrap();
    assert_eq!(
        (got.n_tokens, got.text),
        (
            raw.len(),
            continuation_text(&m.tok, *raw_ids.last().unwrap(), &raw)
        )
    );
    // A file without a recognised template refuses chat.
    let plain = imported(&llama::tiny_llama_bos_eos());
    assert_eq!(plain.chat, None);
    let e = plain.generate(&chat).unwrap_err().to_string();
    assert!(e.contains("no chat template"), "{e}");
}

#[test]
fn stop_strings_and_max_tokens_end_the_generation() {
    let m = imported(&llama::tiny_llama(&[]));
    let full = m.generate(&req("ab", 10, &[])).unwrap();
    assert_eq!(full.n_tokens, 10, "{full:?}");
    assert_eq!(m.generate(&req("ab", 3, &[])).unwrap().n_tokens, 3);
    // Stop at the first occurrence of the third generated character.
    let ch = full.text.chars().nth(2).unwrap().to_string();
    let cut = full.text.find(&ch).unwrap();
    let g = m.generate(&req("ab", 10, &[&ch])).unwrap();
    assert_eq!(g.text, full.text[..cut]);
    assert!(g.n_tokens <= 3 && g.n_tokens >= 1, "{g:?}");
    // A stop that never appears changes nothing.
    assert_eq!(m.generate(&req("ab", 10, &["zzzz"])).unwrap(), full);
    // The context window (16) caps the generation; a long prompt is cut, not refused.
    assert_eq!(m.generate(&req("ab", 99, &[])).unwrap().n_tokens, 14);
    assert!(m.generate(&req(&"a".repeat(16), 1, &[])).is_ok());
    assert!(
        m.generate(&req("", 1, &[])).is_err(),
        "an empty prompt without BOS"
    );
}
