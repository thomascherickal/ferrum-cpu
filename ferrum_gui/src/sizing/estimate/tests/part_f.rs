use super::*;

#[test]
fn generate_and_evaluate_use_the_model_facts() {
    let h = hw(8, Some(14_000));
    let slm = |matmul: u64| SlmFacts {
        params: matmul + 100_000,
        matmul_params: matmul,
        vocab: 1024,
        file_bytes: 2_000_000,
    };
    let gen = |m: u64, chars: usize| {
        secs(&estimate(
            JobKind::Generate,
            &JobParams {
                slm: Some(slm(m)),
                num_chars: chars,
                ..JobParams::default()
            },
            &h,
            None,
        ))
    };
    assert!(gen(400_000, 2000) > gen(400_000, 200));
    assert!(gen(4_000_000, 200) > gen(400_000, 200));
    // Generation does not speed up with cores.
    let p = JobParams {
        slm: Some(slm(400_000)),
        num_chars: 600,
        ..JobParams::default()
    };
    assert_eq!(
        secs(&estimate(JobKind::Generate, &p, &hw(2, Some(14_000)), None)),
        secs(&estimate(JobKind::Generate, &p, &h, None))
    );
    // A token budget replaces the character budget (the Generate tab's "Max tokens").
    let tokens = |max_new: usize| {
        secs(&estimate(
            JobKind::Generate,
            &JobParams {
                slm: Some(slm(400_000)),
                num_chars: 200,
                max_new,
                ..JobParams::default()
            },
            &h,
            None,
        ))
    };
    assert!(
        tokens(2000) > tokens(0),
        "2000 tokens cost more than 200 chars"
    );
    assert!(tokens(10) < tokens(0), "10 tokens cost less than 200 chars");
    // ~ Manual §13.2: 0.26-0.29 ms/token for the 0.5M model (+ load): 600 chars is ~257 tokens.
    let g = gen(396_960, 600);
    assert!((0.03..0.4).contains(&(g - 0.05 - 2e6 / 200e6)), "{g}");
    let ev = |bytes: u64, t: usize| {
        secs(&estimate(
            JobKind::Evaluate,
            &JobParams {
                slm: Some(slm(400_000)),
                text_bytes: Some(bytes),
                ..JobParams::default()
            },
            &hw(t, Some(14_000)),
            None,
        ))
    };
    assert!(ev(200_000, 8) > ev(100_000, 8));
    assert!(ev(100_000, 1) > ev(100_000, 8));
    // Pasted text counts when there is no file.
    let pasted = JobParams {
        slm: Some(slm(400_000)),
        text_chars: 100_000,
        ..JobParams::default()
    };
    assert!((secs(&estimate(JobKind::Evaluate, &pasted, &h, None)) - ev(100_000, 8)).abs() < 1e-9);
}
