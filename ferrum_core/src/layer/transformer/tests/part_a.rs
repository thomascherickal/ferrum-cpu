use super::*;

#[test]
fn transformer_block_forward_output_shape() {
    // ctx=4, heads=2, dim=8, hidden=16
    let block = minimal_block(4, 2, 8, 16);
    // Input: [B*T, dim] = [1*4, 8]
    let x = Tensor::matrix(4, 8, vec![0.1f32; 32]).unwrap();
    let y = block.forward(&x).unwrap();
    assert_eq!(y.shape, vec![4, 8]);
}

#[test]
fn transformer_block_forward_batch_shape() {
    // batch=2, ctx=4, dim=8 → input [8, 8]
    let block = minimal_block(4, 2, 8, 16);
    let x = Tensor::matrix(8, 8, vec![0.05f32; 64]).unwrap();
    let y = block.forward(&x).unwrap();
    assert_eq!(y.shape, vec![8, 8]);
}

#[test]
fn transformer_block_output_is_finite() {
    let block = minimal_block(4, 2, 8, 16);
    let x = Tensor::matrix(4, 8, (0..32).map(|i| i as f32 * 0.01).collect()).unwrap();
    let y = block.forward(&x).unwrap();
    assert!(y.data.iter().all(|v| v.is_finite()), "NaN/Inf in output");
}

#[test]
fn transformer_block_wrong_embedding_dim_errors() {
    let block = minimal_block(4, 2, 8, 16);
    // width 5 instead of 8
    let x = Tensor::matrix(4, 5, vec![0.0; 20]).unwrap();
    assert!(matches!(block.forward(&x), Err(InferError::DimMismatch(_))));
}

#[test]
fn transformer_block_rows_not_divisible_by_context_len_errors() {
    let block = minimal_block(4, 2, 8, 16);
    // 6 rows, context_len=4: 6 % 4 ≠ 0
    let x = Tensor::matrix(6, 8, vec![0.0; 48]).unwrap();
    assert!(matches!(block.forward(&x), Err(InferError::DimMismatch(_))));
}

#[test]
fn transformer_block_attention_stored_after_forward() {
    let block = minimal_block(4, 2, 8, 16);
    let x = Tensor::matrix(4, 8, vec![0.1f32; 32]).unwrap();
    block.forward(&x).unwrap();
    let attn = block.last_attention.borrow();
    // Shape: [batch=1, heads=2, T=4, T=4] = 32 elements
    assert_eq!(attn.len(), 2 * 4 * 4);
}

#[test]
fn transformer_block_causal_mask_enforced() {
    // Causal mask: attn[i, j] should be 0 for j > i.
    let block = minimal_block(4, 1, 8, 16);
    let x = Tensor::matrix(4, 8, (0..32).map(|i| (i as f32) * 0.1).collect()).unwrap();
    block.forward(&x).unwrap();
    let attn = block.last_attention.borrow();
    let t = 4;
    for qi in 0..t {
        for ki in 0..t {
            if ki > qi {
                // Future tokens must have zero attention weight
                let w = attn[qi * t + ki];
                assert!(w < 1e-6, "attn[{qi},{ki}]={w} should be ~0 (causal mask)");
            }
        }
    }
}

#[test]
fn transformer_block_attention_rows_sum_to_one() {
    let block = minimal_block(4, 2, 8, 16);
    let x = Tensor::matrix(4, 8, vec![0.3f32; 32]).unwrap();
    block.forward(&x).unwrap();
    let attn = block.last_attention.borrow();
    // Each query row of the attention matrix should sum to 1 (softmax)
    let t = 4;
    let heads = 2;
    for h in 0..heads {
        for qi in 0..t {
            let base = (h * t + qi) * t;
            let row_sum: f32 = attn[base..base + t].iter().sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-5,
                "head {h} row {qi}: attn sum = {row_sum}"
            );
        }
    }
}
