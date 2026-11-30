use super::*;

#[test]
fn read_fully_retries_interrupts_stops_at_eof_and_surfaces_errors() {
    let mut buf = [0u8; 4];
    let mut r = Flaky {
        step: 0,
        fail_at_end: false,
    };
    assert_eq!(read_fully(&mut r, &mut buf).unwrap(), 1);
    assert_eq!(buf[0], 7);

    let mut r = Flaky {
        step: 0,
        fail_at_end: true,
    };
    let err = read_fully(&mut r, &mut buf).unwrap_err();
    assert!(err.to_string().contains("disk on fire"), "{err}");
}
