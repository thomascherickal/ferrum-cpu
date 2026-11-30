use super::*;

#[test]
fn alignment_padding_and_reordered_offsets_still_load() {
    // 5 floats = 20 bytes, so the writer pads 12 bytes between tensors.
    let (bytes, _) = n_tensor_file(3, 5);
    let (p, o) = parse_and_open(&bytes);
    let (p, o) = (p.unwrap(), o.unwrap());
    assert_eq!(p.tensors[1].offset, 32);
    assert_eq!(o.dequantize(&o.tensors[2]).unwrap()[0], 10.0);
    // Reverse the on-disk order (directory order unchanged): t0 <- slot 2.
    let mut re = bytes.clone();
    for (idx, off) in [(0, 64), (1, 32), (2, 0)] {
        patch_tensor_offset(&mut re, idx, off);
    }
    let (p, o) = parse_and_open(&re);
    let (p, o) = (p.unwrap(), o.unwrap());
    assert_eq!(p.dequantize(&p.tensors[0]).unwrap()[0], 10.0);
    assert_eq!(o.dequantize(&o.tensors[2]).unwrap()[0], 0.0);
}

#[test]
fn overlapping_and_oversized_tensors_are_rejected_by_parse_and_open() {
    let (bytes, _) = n_tensor_file(3, 8);
    // Two tensors overlapping (t1 moved onto t0).
    let mut ov = bytes.clone();
    patch_tensor_offset(&mut ov, 1, 0);
    // A tensor partly overlapping its neighbour (t2 starts 4 bytes early).
    let mut part = bytes.clone();
    patch_tensor_offset(&mut part, 2, 60);
    for bad in [ov, part] {
        let (p, o) = parse_and_open(&bad);
        for e in [p.err().unwrap(), o.err().unwrap()] {
            assert!(e.to_string().contains("overlap"), "{e}");
        }
    }
    // Extent past the data section: offset moved out, and tail truncated.
    let mut far = bytes.clone();
    patch_tensor_offset(&mut far, 0, 1 << 20);
    for bad in [far, bytes[..bytes.len() - 1].to_vec()] {
        let (p, o) = parse_and_open(&bad);
        for e in [p.err().unwrap(), o.err().unwrap()] {
            assert!(e.to_string().contains("past EOF"), "{e}");
        }
    }
    // Control: the unmodified file loads.
    let (p, o) = parse_and_open(&bytes);
    p.unwrap();
    o.unwrap();
}

#[test]
fn many_tensors_aliasing_one_buffer_fail_fast_without_allocating() {
    // The quadratic-allocation attack: N tensors each claim the same
    // 4 KiB at offset 0 (N x 4 KiB = 12 MiB claimed from a ~100 KiB file).
    let (mut bytes, start) = n_tensor_file(3000, 1024);
    for i in 0..3000 {
        patch_tensor_offset(&mut bytes, i, 0);
    }
    bytes.truncate(start + 4096);
    assert!(bytes.len() < 200_000, "{}", bytes.len());
    let t = std::time::Instant::now();
    let (p, o) = parse_and_open(&bytes);
    for e in [p.err().unwrap(), o.err().unwrap()] {
        assert!(e.to_string().contains("overlap"), "{e}");
    }
    assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
}

#[test]
fn bounded_accepts_up_to_max_and_rejects_beyond() {
    assert_eq!(bounded(0, 0, "x").unwrap(), 0);
    assert_eq!(bounded(7, 7, "x").unwrap(), 7);
    let e = bounded(8, 7, "block_count").unwrap_err().to_string();
    assert!(e.contains("block_count = 8") && e.contains("(7)"), "{e}");
}

#[test]
fn check_extents_allows_empty_only_as_1d_zero() {
    check_extents(&[ti("e", &[0], GGML_F32, 0)], 0).unwrap();
    // A zero anywhere in a multi-dim (or 1-D-of-0-in-2-D) shape lets the
    // other dims claim anything for free: rejected, whatever the type.
    for dims in [&[0u64, 1 << 40][..], &[1 << 40, 0], &[0, 0], &[4, 0, 4]] {
        for ty in [GGML_F32, GGML_Q8_0, 99] {
            let e = extents_err(&[ti("z", dims, ty, 0)], 64);
            assert!(e.contains("only a 1-D [0]"), "{dims:?}: {e}");
        }
    }
}
