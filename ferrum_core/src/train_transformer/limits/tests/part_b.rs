use super::*;

#[test]
fn absurd_dimensions_are_an_error_not_an_allocation_abort() {
    // Each of these used to ask the allocator for 100 GB - 3 TB and abort.
    let mut r = Rng::new(1);
    for (v, c, e, h, hid, b) in [
        (512, 64, 100_000_000, 1, 1, 1),     // embed
        (512, 64, 64, 1, 64, 1_000_000_000), // blocks
        (usize::MAX, 4, 8, 2, 16, 1),        // vocab overflow
        (4_000_000_000, 4, 8, 2, 16, 1),     // vocab
        (512, 4_000_000_000, 8, 2, 16, 1),   // context
        (512, 64, 64, 1, usize::MAX, 1),     // hidden overflow
        (512, 64, 4096, 1, 4096, 4096),      // just over MAX_PARAMS
    ] {
        let err = TransformerNet::new(v, c, e, h, hid, b, &mut r).err();
        assert!(
            err.as_ref()
                .is_some_and(|x| x.to_string().contains("model too large")),
            "{v},{c},{e}: {err:?}"
        );
    }
    // Boundary: the 507k reference config and a tiny net pass; the cap itself is exact.
    assert_eq!(
        TransformerNet::check_size(1024, 128, 96, 320, 3).unwrap(),
        507_552
    );
    let exact = TransformerNet::MAX_PARAMS;
    // vocab chosen so params == MAX_PARAMS + k: check_size is monotone around the cap.
    let (e, ctx) = (64usize, 1usize);
    let fixed = TransformerNet::check_size(1, ctx, e, 1, 1).unwrap();
    let per_vocab = 2 * e;
    let v_ok = (exact - fixed) / per_vocab + 1;
    assert!(TransformerNet::check_size(v_ok, ctx, e, 1, 1).is_ok());
    assert!(TransformerNet::check_size(v_ok + 1, ctx, e, 1, 1).is_err());
}
