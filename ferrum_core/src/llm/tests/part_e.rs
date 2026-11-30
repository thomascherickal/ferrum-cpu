use super::*;

#[test]
fn generate_until_matches_generate_and_stops_where_the_hook_says() {
    let model = tiny_model();
    let params = SamplingParams::with_temperature(0.8);
    let plain = model
        .generate(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7))
        .unwrap();
    let never = model
        .generate_until(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7), &mut |_| {
            false
        })
        .unwrap();
    assert_eq!(plain, never);
    // The hook sees every prefix of the output and stopping keeps the token it saw last.
    let mut seen = Vec::new();
    let part = model
        .generate_until(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7), &mut |out| {
            seen.push(out.to_vec());
            out.len() == 4
        })
        .unwrap();
    assert_eq!(part, plain[..4]);
    assert_eq!(
        seen,
        (1..=4).map(|n| plain[..n].to_vec()).collect::<Vec<_>>()
    );
    // A token in `stops` ends the run before the hook is asked.
    let stop = plain[1];
    let mut asked = 0;
    let out = model
        .generate_until(
            &[1, 2, 3],
            10,
            &params,
            &[stop],
            &mut Rng::new(7),
            &mut |_| {
                asked += 1;
                false
            },
        )
        .unwrap();
    let first = plain.iter().position(|&t| t == stop).unwrap();
    assert_eq!(out, plain[..=first]);
    assert_eq!(asked, first);
}

#[test]
fn generate_until_cancellable_honours_both_the_flag_and_the_hook() {
    let model = tiny_model();
    let params = SamplingParams::with_temperature(0.8);
    let plain = model
        .generate(&[1, 2, 3], 10, &params, &[], &mut Rng::new(7))
        .unwrap();
    let run = |cancel: bool, until: usize| {
        model
            .generate_until_cancellable(
                &[1, 2, 3],
                10,
                &params,
                &[],
                &mut Rng::new(7),
                &|| cancel,
                &mut |out| out.len() == until,
            )
            .unwrap()
    };
    assert_eq!(run(false, 0), plain);
    assert_eq!(run(false, 3), plain[..3]);
    assert!(run(true, 0).is_empty());
}
