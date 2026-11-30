use super::*;

#[test]
fn json_uses_the_names_the_ui_reads() {
    let v = serde_json::to_value(preflight(&defaults(), &hw(Some(8_000)), None)).unwrap();
    for k in [
        "params",
        "peakRamMb",
        "ramAvailableMb",
        "ramLimitMb",
        "fitsInRam",
        "seconds",
        "llamaCpp",
        "problems",
    ] {
        assert!(v.get(k).is_some(), "{k} missing in {v}");
    }
    assert_eq!(v["llamaCpp"]["runs"], true);
}
