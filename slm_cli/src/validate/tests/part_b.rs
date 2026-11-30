use super::*;

#[test]
fn regularizer_and_budget_flags_reject_nonsense() {
    assert!(check_regularizers(0.0, 0.0, 0.0).is_ok());
    assert!(check_regularizers(0.5, 0.01, 1.0).is_ok());
    for (d, w, c, flag) in [
        (1.0, 0.0, 0.0, "--dropout"),
        (-0.1, 0.0, 0.0, "--dropout"),
        (f32::NAN, 0.0, 0.0, "--dropout"),
        (0.0, -1.0, 0.0, "--weight_decay"),
        (0.0, f32::NAN, 0.0, "--weight_decay"),
        (0.0, f32::INFINITY, 0.0, "--weight_decay"),
        (0.0, 0.0, -1.0, "--clip"),
        (0.0, 0.0, f32::NAN, "--clip"),
    ] {
        let e = check_regularizers(d, w, c).unwrap_err();
        assert!(e.contains(flag), "{flag}: {e}");
    }
    assert!(check_token_budget(0.0).is_ok() && check_token_budget(5e7).is_ok());
    for t in [f64::NAN, -5.0, f64::INFINITY] {
        assert!(check_token_budget(t).unwrap_err().contains("--tokens"));
    }
}
