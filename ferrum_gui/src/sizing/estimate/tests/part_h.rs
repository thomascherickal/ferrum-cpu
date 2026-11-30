use super::*;

#[test]
fn every_kind_returns_an_estimate_and_a_gpu_never_changes_it() {
    let kinds = [
        JobKind::Instant,
        JobKind::Download,
        JobKind::LoadFile,
        JobKind::CleanText,
        JobKind::Train,
        JobKind::Generate,
        JobKind::Evaluate,
        JobKind::ModelInfo,
        JobKind::GgufInfo,
        JobKind::GgufRun,
        JobKind::GgufFinetune,
        JobKind::GgufExport,
        JobKind::Capability,
        JobKind::Prepare,
        JobKind::RuntimeExport,
        JobKind::Tokenize,
        JobKind::Serve,
    ];
    let mut nogpu = hw(8, Some(14_000));
    nogpu.gpus.clear();
    let with = hw(8, Some(14_000));
    for k in kinds {
        let p = JobParams::default();
        let (a, b) = (estimate(k, &p, &with, None), estimate(k, &p, &nogpu, None));
        assert_eq!(a, b, "{k:?}: a GPU must not change an estimate");
        assert!(!a.uses_gpu && a.kind == k);
        if k != JobKind::Instant {
            assert!(
                a.notes.iter().any(|n| n.contains("not used by Ferrum")),
                "{k:?}"
            );
        }
        if let (Some(lo), Some(s), Some(hi)) = (a.low_seconds, a.seconds, a.high_seconds) {
            assert!(lo <= s && s <= hi, "{k:?}");
        }
    }
}

#[test]
fn json_in_and_out_match_what_the_ui_sends_and_reads() {
    let k: JobKind = serde_json::from_str("\"gguf_finetune\"").unwrap();
    assert_eq!(k, JobKind::GgufFinetune);
    assert!(serde_json::from_str::<JobKind>("\"nonsense\"").is_err());
    // Missing fields default; unknown fields are ignored.
    let p: JobParams =
        serde_json::from_str(r#"{"contextLen":16,"embedDim":32,"maxTokens":50000000,"extra":1}"#)
            .unwrap();
    assert_eq!(
        (p.context_len, p.embed_dim, p.max_tokens, p.epochs),
        (16, 32, 50_000_000, 0)
    );
    let e = estimate(
        JobKind::Train,
        &row(16, 32, 4, 2, 64, 512),
        &hw(8, Some(9000)),
        None,
    );
    let v = serde_json::to_value(&e).unwrap();
    for key in [
        "kind",
        "seconds",
        "lowSeconds",
        "highSeconds",
        "peakRamMb",
        "ramLimitMb",
        "ramAvailableMb",
        "fitsInRam",
        "threadsUsed",
        "usesGpu",
        "notes",
    ] {
        assert!(v.get(key).is_some(), "missing {key}");
    }
    assert_eq!(v["kind"], "train");
}
