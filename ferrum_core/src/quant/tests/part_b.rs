use super::*;

#[test]
fn q8_0_cols_blocks_run_down_each_column_and_match_transposed_rows() {
    let (rows, cols) = (64usize, 5usize);
    let orig: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 29 % 97) as f32 - 48.0) * (1.0 + (i % cols) as f32))
        .collect();
    let mut w = orig.clone();
    fake_quantize_q8_0_cols(&mut w, rows, cols);
    // reference: transpose to [cols][rows] (GGML ne0 = rows), snap rows, transpose back
    let mut t: Vec<f32> = (0..cols)
        .flat_map(|j| (0..rows).map(move |i| (i, j)))
        .map(|(i, j)| orig[i * cols + j])
        .collect();
    fake_quantize_q8_0_rows(&mut t, rows);
    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(w[i * cols + j], t[j * rows + i], "({i},{j})");
        }
    }
}

#[test]
fn q8_0_degenerate_shapes_are_noops() {
    let orig = vec![1.5f32; 64];
    let mut w = orig.clone();
    fake_quantize_q8_0_rows(&mut w, 0);
    fake_quantize_q8_0_cols(&mut w, 0, 4);
    fake_quantize_q8_0_cols(&mut w, 63, 1);
    assert_eq!(w, orig);
    assert!(q8_0_eligible(32) && q8_0_eligible(0) && q8_0_eligible(4096));
    assert!(!q8_0_eligible(31) && !q8_0_eligible(33) && !q8_0_eligible(48));
}

#[test]
fn q8_0_ineligible_is_untouched_and_rows_snap() {
    let orig: Vec<f32> = (0..48 * 3).map(|i| i as f32 * 0.013).collect();
    let mut w = orig.clone();
    fake_quantize_q8_0_cols(&mut w, 48, 3);
    fake_quantize_q8_0_rows(&mut w, 48);
    assert_eq!(w, orig);
    let mut r: Vec<f32> = (0..64).map(|i| (i as f32).sin()).collect();
    fake_quantize_q8_0_rows(&mut r, 32);
    assert_ne!(r, (0..64).map(|i| (i as f32).sin()).collect::<Vec<_>>());
}

#[test]
fn fake_quantize_snaps_to_int8_grid() {
    let mut data: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
    assert!(fake_quantize_int8(&mut data));
    let scale = int8_scale(&data);
    for &v in &data {
        let q = v / scale;
        assert!(
            (q - q.round()).abs() < 1e-4,
            "{v} is not an int8 multiple of scale {scale}"
        );
    }
}

#[test]
fn fake_quantize_is_idempotent() {
    let mut data: Vec<f32> = (0..100).map(|i| (i as f32 * 0.37).cos() * 2.0).collect();
    fake_quantize_int8(&mut data);
    let once = data.clone();
    fake_quantize_int8(&mut data);
    for (a, b) in once.iter().zip(&data) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn fake_quantize_bounds_error_by_half_scale() {
    let original: Vec<f32> = (0..256).map(|i| (i as f32 * 0.211).sin() * 0.5).collect();
    let mut data = original.clone();
    fake_quantize_int8(&mut data);
    let scale = int8_scale(&original);
    for (o, q) in original.iter().zip(&data) {
        assert!((o - q).abs() <= scale * 0.5 + 1e-6);
    }
}

#[test]
fn short_and_nonfinite_tensors_untouched() {
    let mut short = vec![0.3f32; QUANT_MIN_LEN - 1];
    assert!(!fake_quantize_int8(&mut short));
    assert!(short.iter().all(|&v| v == 0.3));

    let mut bad = vec![1.0f32; QUANT_MIN_LEN];
    bad[7] = f32::NAN;
    assert!(!fake_quantize_int8(&mut bad));
}

#[test]
fn all_zero_tensor_is_fine() {
    let mut zeros = vec![0.0f32; QUANT_MIN_LEN];
    assert!(fake_quantize_int8(&mut zeros));
    assert!(zeros.iter().all(|&v| v == 0.0));
}
