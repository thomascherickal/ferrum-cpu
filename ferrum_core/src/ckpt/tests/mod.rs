use super::*;

const ARCH: &str = "ferrum-test-checkpoint";

fn sample() -> Vec<u8> {
    let mut b = begin(ARCH);
    put_u32(&mut b, "dim", 7);
    put_u64(&mut b, "step", u64::MAX - 1);
    put_bool(&mut b, "flag", true);
    put_param(
        &mut b,
        0,
        &[1.0, -2.5],
        &[f32::MIN_POSITIVE, 0.0],
        &[3.0, 4.0],
    );
    b.into_bytes()
}

mod part_a;
mod part_b;
