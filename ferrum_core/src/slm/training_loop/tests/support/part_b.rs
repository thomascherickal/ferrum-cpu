use super::*;

/// Train `stop` steps (a token budget), resume to the full run, and return the epoch ends
/// of the resumed run and its final checkpoint. `edit` may rewrite the interrupted checkpoint.
pub(in super::super) fn interrupted_run(
    tag: &str,
    stop: u64,
    threads: usize,
    edit: impl Fn(Vec<u8>) -> Vec<u8>,
) -> (Vec<u64>, Vec<u8>) {
    let corpus = RESUME_CORPUS.repeat(5);
    let ck = scratch_ckpt(tag);
    let short = TransformerConfig {
        max_tokens: stop * 2 * 8,
        ..drift_cfg(&ck)
    };
    assert_eq!(
        epoch_ends_threaded(&corpus, &short, threads).last(),
        Some(&stop)
    );
    std::fs::write(&ck, edit(std::fs::read(&ck).unwrap())).unwrap();
    let resumed = TransformerConfig {
        resume: true,
        ..drift_cfg(&ck)
    };
    let ends = epoch_ends_threaded(&corpus, &resumed, threads);
    (ends, std::fs::read(&ck).unwrap())
}
