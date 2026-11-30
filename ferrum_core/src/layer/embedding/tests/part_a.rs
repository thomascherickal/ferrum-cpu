use super::*;

#[test]
fn embedding_lookup_and_positional_addition() {
    let emb = Embedding::new(
        3,
        4,
        2,
        vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
        vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    .unwrap();
    let x = Tensor::matrix(2, 3, vec![0.0, 2.0, 1.0, 1.0, 0.0, 2.0]).unwrap();
    let y = emb.forward(&x).unwrap();
    assert_eq!(y.shape, vec![6, 2]);
    // seq 0, pos 0, tok 0: token[0]=[1,10] + pos[0]=[0.1,0.2] = [1.1, 10.2]
    assert!((y.data[0] - 1.1).abs() < 1e-5);
    assert!((y.data[1] - 10.2).abs() < 1e-5);
}

#[test]
fn embedding_rank1_input_accepted() {
    let emb = Embedding::new(4, 8, 2, vec![0.0; 8], vec![0.0; 16]).unwrap();
    let x = Tensor::vector(vec![0.0, 1.0, 2.0]);
    // rank-1 = single sequence of 3 tokens
    assert!(emb.forward(&x).is_ok());
}

#[test]
fn embedding_new_wrong_token_weight_len_errors() {
    assert!(Embedding::new(3, 4, 2, vec![0.0; 5], vec![0.0; 8]).is_err());
}

#[test]
fn embedding_new_wrong_pos_weight_len_errors() {
    assert!(Embedding::new(3, 4, 2, vec![0.0; 6], vec![0.0; 7]).is_err());
}

#[test]
fn embedding_seq_exceeds_max_seq_len_errors() {
    let emb = Embedding::new(5, 4, 2, vec![0.0; 10], vec![0.0; 8]).unwrap();
    // seq_len=6 > max_seq_len=4
    let x = Tensor::matrix(1, 6, vec![0.0; 6]).unwrap();
    assert!(matches!(emb.forward(&x), Err(InferError::DimMismatch(_))));
}

#[test]
fn embedding_oob_token_index_errors() {
    let emb = Embedding::new(3, 4, 2, vec![0.0; 6], vec![0.0; 8]).unwrap();
    let x = Tensor::matrix(1, 2, vec![0.0, 9.0]).unwrap(); // token 9 ≥ vocab_size=3
    assert!(matches!(emb.forward(&x), Err(InferError::DimMismatch(_))));
}

#[test]
fn embedding_rank3_input_errors() {
    let emb = Embedding::new(5, 4, 2, vec![0.0; 10], vec![0.0; 8]).unwrap();
    let x = Tensor::new(vec![1, 2, 2], vec![0.0; 4]).unwrap();
    assert!(emb.forward(&x).is_err());
}

#[test]
fn embedding_accessors() {
    let emb = Embedding::new(10, 32, 64, vec![0.0; 640], vec![0.0; 2048]).unwrap();
    assert_eq!(emb.vocab_size(), 10);
    assert_eq!(emb.max_seq_len(), 32);
    assert_eq!(emb.embedding_dim(), 64);
}

#[test]
fn embedding_name() {
    let emb = Embedding::new(5, 8, 16, vec![0.0; 80], vec![0.0; 128]).unwrap();
    let name = emb.name();
    assert!(name.contains("vocab=5") && name.contains("dim=16"));
}

#[test]
fn embed_one_matches_batch_forward() {
    let emb = Embedding::new(
        3,
        4,
        2,
        vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
        vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    .unwrap();
    let x = Tensor::matrix(1, 3, vec![0.0, 2.0, 1.0]).unwrap();
    let batch = emb.forward(&x).unwrap();
    for pos in 0..3 {
        let tok = x.data[pos] as usize;
        let one = emb.embed_one(tok, pos).unwrap();
        for d in 0..2 {
            assert!((one.data[d] - batch.data[pos * 2 + d]).abs() < 1e-6);
        }
    }
    assert!(emb.embed_one(9, 0).is_err()); // token OOB
    assert!(emb.embed_one(0, 9).is_err()); // position OOB
}
