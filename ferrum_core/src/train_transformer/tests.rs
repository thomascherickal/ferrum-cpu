use super::TransformerNet;
use crate::rng::Rng;

#[test]
fn invalid_configs_rejected() {
    let mut rng = Rng::new(1);
    assert!(TransformerNet::new(5, 3, 7, 2, 6, 1, &mut rng).is_err()); // 7 % 2 ≠ 0
    assert!(TransformerNet::new(5, 3, 4, 0, 6, 1, &mut rng).is_err());
    assert!(TransformerNet::new(0, 3, 4, 2, 6, 1, &mut rng).is_err());
    assert!(TransformerNet::new(5, 3, 4, 2, 6, 0, &mut rng).is_err());
}
