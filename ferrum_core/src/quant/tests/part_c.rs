use super::*;

// ── Per-channel quantization (§7) ─────────────────────────────────────────
#[test]
fn per_channel_each_row_on_its_own_grid() {
    let channels = 4;
    let row = 32; // 4×32 = 128 ≥ QUANT_MIN_LEN
    let mut data: Vec<f32> = (0..channels * row)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    // Give one row a large outlier so its scale differs from the others.
    data[2 * row + 5] = 50.0;
    assert!(fake_quantize_int8_per_channel(&mut data, channels));

    let scales = int8_scales_per_channel(&data, channels);
    for (c, chunk) in data.chunks(row).enumerate() {
        for &v in chunk {
            let q = v / scales[c];
            assert!((q - q.round()).abs() < 1e-3, "row {c}: {v} off its grid");
        }
    }
    // The outlier row's scale is much larger than a neighbour's.
    assert!(
        scales[2] > scales[0] * 5.0,
        "outlier did not localise to its row"
    );
}

#[test]
fn per_channel_beats_per_tensor_with_a_localized_outlier() {
    // A weight matrix where one channel holds a large outlier. Per-tensor
    // quantization inflates the global scale and coarsens every channel;
    // per-channel confines the coarseness to the outlier's channel, so the
    // overall reconstruction error is much smaller.
    let channels = 8;
    let row = 32;
    let original: Vec<f32> = (0..channels * row)
        .map(|i| ((i as f32 * 0.07).sin()) * 0.5)
        .collect();
    let mut with_outlier = original.clone();
    with_outlier[3] = 40.0; // outlier in channel 0

    let mut per_tensor = with_outlier.clone();
    fake_quantize_int8(&mut per_tensor);
    let mut per_channel = with_outlier.clone();
    fake_quantize_int8_per_channel(&mut per_channel, channels);

    // Error measured over the clean channels (1..) where the two schemes
    // differ: per-tensor still carries the outlier-inflated scale there.
    let err = |q: &[f32]| -> f32 {
        with_outlier[row..]
            .iter()
            .zip(&q[row..])
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
    };
    let e_tensor = err(&per_tensor);
    let e_channel = err(&per_channel);
    assert!(
        e_channel * 5.0 < e_tensor,
        "per-channel ({e_channel:.4}) should be far below per-tensor ({e_tensor:.4})"
    );
}

#[test]
fn per_channel_single_channel_equals_per_tensor() {
    let mut a: Vec<f32> = (0..128).map(|i| (i as f32 * 0.21).cos()).collect();
    let mut b = a.clone();
    fake_quantize_int8(&mut a);
    fake_quantize_int8_per_channel(&mut b, 1);
    assert_eq!(a, b);
}

// ── In-memory QWeight (§Opt#1) ────────────────────────────────────────────
#[test]
fn qweight_int8_roundtrip_bounded_by_half_scale() {
    let (rows, cols) = (5, 40);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| (i as f32 * 0.017).sin() * 1.3)
        .collect();
    let qw = QWeight::from_f32(&data, rows, cols, QKind::Int8);
    assert_eq!(qw.kind, QKind::Int8);
    assert_eq!(qw.resident_bytes(), rows * cols + rows * 4);
    let back = qw.to_f32();
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let scale = int8_scale(row);
        for c in 0..cols {
            assert!((row[c] - back[r * cols + c]).abs() <= scale * 0.5 + 1e-6);
        }
    }
}
