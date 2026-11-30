use super::*;

/// The round-1 bypass: every `*.data` tensor aliases the same bytes, with
/// a header chosen so the summed element count equals the architecture's
/// parameter count. Rejected centrally (overlap) before any net exists,
/// and by `check_header` on its own once the aliasing is removed.
#[test]
fn aliased_tensor_checkpoint_is_rejected_quickly() {
    const BLOCKS: usize = 100;
    const L: u64 = 1001; // elements per aliased `*.data` tensor (odd)
    let n_params = 5 + 16 * BLOCKS;
    // embed = heads = hidden = ctx = 1: total params = 2*vocab + 16*blocks + 3
    // must equal n_params * L, so vocab is solved for.
    let vocab = (n_params as u64 * L - (16 * BLOCKS as u64 + 3)) / 2;
    let mut b = crate::ckpt::begin("ferrum-checkpoint");
    for (k, v) in [
        ("vocab", vocab as usize),
        ("context", 1),
        ("embed", 1),
        ("heads", 1),
        ("hidden", 1),
        ("blocks", BLOCKS),
    ] {
        crate::ckpt::put_u32(&mut b, k, v);
    }
    crate::ckpt::put_bool(&mut b, "qat", false);
    crate::ckpt::put_bool(&mut b, "tie", false);
    crate::ckpt::put_u64(&mut b, "step", 0);
    crate::ckpt::put_u64(&mut b, "rng", 1);
    let data = vec![0.0f32; L as usize];
    for i in 0..n_params {
        crate::ckpt::put_param(&mut b, i, &data, &[0.0], &[0.0]);
    }
    let clean = b.into_bytes();
    // The file is ~(3 * n_params) directory entries plus ~L*4 data bytes
    // after aliasing; the net it claims would be ~2*vocab*16 B = ~51 MB.
    let mut bytes = clean.clone();
    for i in 0..3 * n_params {
        crate::gguf::patch_tensor_offset(&mut bytes, i, 0);
    }
    let t = std::time::Instant::now();
    let e = TransformerNet::load_checkpoint(&bytes).err().unwrap();
    assert!(e.to_string().contains("overlap"), "{e}");
    assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
    // Without aliasing the tensors are legitimate extents but wrong dims
    // for this header (data tensors are L long, the header wants 1 or
    // vocab): check_header refuses them before `new` allocates.
    let e = TransformerNet::load_checkpoint(&clean).err().unwrap();
    assert!(e.to_string().contains("does not match its tensors"), "{e}");
}
