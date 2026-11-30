use super::*;

#[test]
fn gradient_check_all_param_groups() {
    let mut rng = Rng::new(3);
    let mut net = tiny_net(&mut rng);
    let tokens = [1usize, 2, 3];
    let targets = [2usize, 3, 4];

    macro_rules! check {
        ($field:ident, $label:expr, $idx:expr) => {
            check_param(
                &mut net,
                &tokens,
                &targets,
                |n, i| n.$field.grad.data[i],
                |n, i, d| n.$field.data.data[i] += d,
                $idx,
                $label,
            );
        };
    }
    macro_rules! check_blk {
        ($field:ident, $label:expr, $idx:expr) => {
            check_param(
                &mut net,
                &tokens,
                &targets,
                |n, i| n.blocks[0].$field.grad.data[i],
                |n, i, d| n.blocks[0].$field.data.data[i] += d,
                $idx,
                $label,
            );
        };
    }

    check!(tok_emb, "tok_emb", &[4, 9, 13]); // rows of tokens 1,2,3
    check!(pos_emb, "pos_emb", &[0, 5, 11]);
    check!(lnf_g, "lnf_g", &[0, 3]);
    check!(lnf_b, "lnf_b", &[1]);
    check!(head_w, "head_w", &[0, 7, 19]);
    check_blk!(ln1_g, "ln1_g", &[0, 2]);
    check_blk!(ln1_b, "ln1_b", &[1]);
    check_blk!(q_w, "q_w", &[0, 5, 15]);
    check_blk!(k_w, "k_w", &[3, 10]);
    check_blk!(v_w, "v_w", &[2, 12]);
    check_blk!(v_b, "v_b", &[1]);
    check_blk!(o_w, "o_w", &[4, 9]);
    check_blk!(ln2_g, "ln2_g", &[0, 3]);
    check_blk!(f1_w, "f1_w", &[0, 11, 20]);
    check_blk!(f1_b, "f1_b", &[2]);
    check_blk!(f2_w, "f2_w", &[5, 17]);
    check_blk!(f2_b, "f2_b", &[0]);
}
