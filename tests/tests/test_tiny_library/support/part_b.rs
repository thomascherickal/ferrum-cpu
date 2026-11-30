use super::*;

/// Train `c` on `threads` shards, in memory or (with `tokens`) streamed from a token file made
/// with that tokenizer. Returns the model bytes and the epochs the callback saw.
pub(in super::super) fn train_on(
    c: &TransformerConfig,
    threads: usize,
    tokens: Option<(&ByteBpeTokenizer, &str)>,
) -> (Vec<u8>, Vec<usize>) {
    let mut eps = Vec::new();
    let m = match tokens {
        None => GenerativeSLM::train_transformer_config_threaded(
            &corpus(),
            c,
            threads,
            &mut Rng::new(7),
            |ep, _| eps.push(ep),
        ),
        Some((tok, path)) => GenerativeSLM::train_transformer_tokens(
            &mut TokenFile::open(path).unwrap(),
            tok,
            c,
            threads,
            &mut Rng::new(7),
            |ep, _| eps.push(ep),
        ),
    }
    .unwrap();
    (m.to_bytes().unwrap(), eps)
}

pub(in super::super) fn ckpt_step(path: &str) -> u64 {
    TransformerNet::checkpoint_info(std::fs::read(path).unwrap())
        .unwrap()
        .step
}

/// Run `base` (N steps) once; then stop it after N / 2 + 3 steps with a token budget, resume it
/// from that checkpoint, and return the uninterrupted and the resumed model bytes.
pub(in super::super) fn uninterrupted_and_resumed(
    t: &Tmp,
    base: &TransformerConfig,
    threads: usize,
    tokens: Option<(&ByteBpeTokenizer, &str)>,
) -> (Vec<u8>, Vec<u8>) {
    let full_ck = t.s(&format!("full{threads}.fckp"));
    let full_cfg = TransformerConfig {
        checkpoint_path: full_ck.clone(),
        ..base.clone()
    };
    let (full, _) = train_on(&full_cfg, threads, tokens);
    let stop = ckpt_step(&full_ck) / 2 + 3;
    let ck = t.s(&format!("mid{threads}.fckp"));
    let short = TransformerConfig {
        checkpoint_path: ck.clone(),
        max_tokens: stop * (base.batch_size * base.context_len) as u64,
        ..base.clone()
    };
    let (_, short_eps) = train_on(&short, threads, tokens);
    assert_eq!(ckpt_step(&ck), stop);
    let resumed_cfg = TransformerConfig {
        checkpoint_path: ck,
        resume: true,
        ..base.clone()
    };
    let (resumed, eps) = train_on(&resumed_cfg, threads, tokens);
    // The resumed run first finishes the epoch the budget cut short.
    assert_eq!(
        eps.first(),
        short_eps.last(),
        "the stop must fall inside an epoch"
    );
    (full, resumed)
}
