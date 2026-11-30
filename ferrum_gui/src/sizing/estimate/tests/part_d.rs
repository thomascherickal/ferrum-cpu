use super::*;

#[test]
fn gguf_run_matches_the_manual_for_a_1b_int4_model() {
    let mut p = JobParams {
        gguf: Some(gguf(1_000_000_000, 65_000_000)),
        quant: "int4".into(),
        max_new: 64,
        prompt_chars: 0,
        ..JobParams::default()
    };
    let h = hw(8, Some(14_000));
    // Decode alone: 100 new tokens minus 1 isolates the per-token time.
    let one = secs(&estimate(
        JobKind::GgufRun,
        &JobParams {
            max_new: 1,
            ..p.clone()
        },
        &h,
        None,
    ));
    let many = secs(&estimate(
        JobKind::GgufRun,
        &JobParams {
            max_new: 101,
            ..p.clone()
        },
        &h,
        None,
    ));
    let tok_s = 100.0 / (many - one);
    assert!(
        (4.5..9.5).contains(&tok_s),
        "{tok_s} tokens/s vs Manual 6.68"
    );
    // 512-token prompt: about 25 s of prefill in the Manual (an estimate there too).
    p.prompt_chars = 4 * 504;
    let pre = secs(&estimate(
        JobKind::GgufRun,
        &JobParams {
            max_new: 0,
            ..p.clone()
        },
        &h,
        None,
    )) - 1e9 / 110e6;
    assert!((15.0..40.0).contains(&pre), "{pre} s");
    // int4 needs less RAM than int8 than f32, and the guard is 90% of free RAM.
    let ram = |q: &str| {
        estimate(
            JobKind::GgufRun,
            &JobParams {
                quant: q.into(),
                ..p.clone()
            },
            &h,
            None,
        )
        .peak_ram_mb
        .unwrap()
    };
    assert!(ram("int4") < ram("int8") && ram("int8") < ram("f32"));
    let e = estimate(JobKind::GgufRun, &p, &h, None);
    assert_eq!(e.ram_limit_mb, Some(14_000.0 * 0.9));
    // Fewer cores: slower decode.
    assert!(secs(&estimate(JobKind::GgufRun, &p, &hw(2, Some(14_000)), None)) > secs(&e));
    // No file chosen: no number.
    assert_eq!(
        estimate(JobKind::GgufRun, &JobParams::default(), &h, None).seconds,
        None
    );
}
