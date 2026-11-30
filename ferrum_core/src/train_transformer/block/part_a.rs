use super::*;

#[derive(Clone)]
pub(in super::super) struct BlockT {
    pub(in super::super) ln1_g: Param,
    pub(in super::super) ln1_b: Param,
    pub(in super::super) q_w: Param,
    pub(in super::super) q_b: Param,
    pub(in super::super) k_w: Param,
    pub(in super::super) k_b: Param,
    pub(in super::super) v_w: Param,
    pub(in super::super) v_b: Param,
    pub(in super::super) o_w: Param,
    pub(in super::super) o_b: Param,
    pub(in super::super) ln2_g: Param,
    pub(in super::super) ln2_b: Param,
    pub(in super::super) f1_w: Param,
    pub(in super::super) f1_b: Param,
    pub(in super::super) f2_w: Param,
    pub(in super::super) f2_b: Param,
}
