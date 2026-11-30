use super::{check_corpus, read_one, refuse_changed, EpochStart};
use crate::{ckpt, MetaValue};

#[test]
fn corpus_check_refuses_only_two_different_ids() {
    assert!(check_corpus(None, Some("sha256:b"), "").is_ok());
    assert!(check_corpus(Some("sha256:a"), None, "").is_ok());
    assert!(check_corpus(Some("sha256:a"), Some("sha256:a"), "").is_ok());
    let e = check_corpus(Some("sha256:a"), Some("sha256:b"), " (hint)")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("corpus sha256:a")
            && e.contains("corpus is sha256:b")
            && e.ends_with("with (hint)"),
        "{e}"
    );
}

#[test]
fn a_changed_setting_is_refused_by_name() {
    assert!(refuse_changed("seq", 8, 8).is_ok());
    let e = refuse_changed("seq", 8, 16).unwrap_err().to_string();
    assert!(
        e.contains("--seq is 16 but the checkpoint was trained with seq 8")
            && e.contains("Resume with --seq 8"),
        "{e}"
    );
}

#[test]
fn one_number_keys_and_epoch_starts_roundtrip() {
    let mut b = ckpt::begin("ferrum-test");
    ckpt::put_u64s(&mut b, "one", &[5]);
    ckpt::put_u64s(&mut b, "two", &[5, 6]);
    let start = EpochStart {
        rng: 9,
        step: 4,
        epoch: 2,
    };
    start.write(&mut b);
    b.meta("ferrum.ckpt.scalar", MetaValue::U64(1));
    let g = ckpt::open(&b.into_bytes(), b"NONE", "ferrum-test").unwrap();
    assert_eq!(read_one(&g, "one").unwrap(), Some(5));
    assert_eq!(read_one(&g, "absent").unwrap(), None);
    assert!(read_one(&g, "two")
        .unwrap_err()
        .to_string()
        .contains("not one number"));
    assert!(read_one(&g, "scalar").is_err());
    assert_eq!(EpochStart::read(&g, 4).unwrap(), Some(start));
    assert!(
        EpochStart::read(&g, 3).is_err(),
        "a start after the checkpoint"
    );

    // Test RunSettings::read when lr_settings is absent
    let mut b2 = ckpt::begin("ferrum-test");
    ckpt::put_u64s(&mut b2, "batch_size", &[4]);
    ckpt::put_u64s(&mut b2, "window_stride", &[1]);
    let g2 = ckpt::open(&b2.into_bytes(), b"NONE", "ferrum-test").unwrap();
    assert_eq!(super::RunSettings::read(&g2).unwrap(), None);
}
