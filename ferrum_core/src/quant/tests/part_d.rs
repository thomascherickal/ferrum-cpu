use super::*;

#[test]
fn qweight_int4_roundtrip_bounded_by_half_scale() {
    // 4-bit: each value within half its row's (max/7) step. Odd `cols`
    // exercises the per-row nibble padding.
    let (rows, cols) = (4, 31);
    let data: Vec<f32> = (0..rows * cols).map(|i| (i as f32 * 0.07).cos()).collect();
    let qw = QWeight::from_f32(&data, rows, cols, QKind::Int4);
    assert_eq!(qw.kind, QKind::Int4);
    // ~⅛ the f32 footprint: ceil(31/2)=16 bytes/row.
    assert_eq!(qw.q.len(), rows * 16);
    let back = qw.to_f32();
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let step = amax / INT4_MAX;
        for c in 0..cols {
            let (want, got) = (row[c], back[r * cols + c]);
            let tol = step * 0.5 + 1e-6;
            assert!((want - got).abs() <= tol, "r{r} c{c}: {want} vs {got}");
        }
    }
}

#[test]
fn qweight_int4_is_eighth_size_of_f32() {
    let (rows, cols) = (64, 64);
    let data = vec![0.5f32; rows * cols];
    let qw = QWeight::from_f32(&data, rows, cols, QKind::Int4);
    // 4 bits/weight vs 32: packed bytes are 1/8 the f32 byte count.
    assert_eq!(qw.q.len(), rows * cols / 2);
    assert_eq!(QKind::Int4.packed_len(rows, cols), rows * cols / 2);
    assert_eq!(QKind::Int8.packed_len(rows, cols), rows * cols);
}

#[test]
fn nibble_sign_extension() {
    assert_eq!(QWeight::nibble_to_i8(0x0), 0);
    assert_eq!(QWeight::nibble_to_i8(0x7), 7);
    assert_eq!(QWeight::nibble_to_i8(0xF), -1);
    assert_eq!(QWeight::nibble_to_i8(0x9), -7);
}

#[test]
fn per_channel_all_zero_channel_stays_zero() {
    let mut data = vec![0.0f32; 64];
    data[32..]
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = i as f32 - 10.0);
    assert!(fake_quantize_int8_per_channel(&mut data, 2));
    assert!(data[..32].iter().all(|&v| v == 0.0));
    assert!(data[32..].iter().any(|&v| v != 0.0));
}

#[test]
fn per_channel_guards_reject_bad_inputs() {
    let mut short = vec![0.5f32; QUANT_MIN_LEN - 1];
    assert!(!fake_quantize_int8_per_channel(&mut short, 1));
    let mut indivisible = vec![0.5f32; 100];
    assert!(!fake_quantize_int8_per_channel(&mut indivisible, 7)); // 100 % 7 ≠ 0
    let mut zero_ch = vec![0.5f32; 100];
    assert!(!fake_quantize_int8_per_channel(&mut zero_ch, 0));
}

#[test]
fn row_bytes_is_one_byte_per_int8_weight_and_a_nibble_per_int4_weight() {
    let w = vec![0.5f32; 3 * 5];
    assert_eq!(QWeight::from_f32(&w, 3, 5, QKind::Int8).row_bytes(), 5);
    assert_eq!(QWeight::from_f32(&w, 3, 5, QKind::Int4).row_bytes(), 3);
}
