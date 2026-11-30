use super::*;

impl BlockT {
    pub(in super::super) fn new(c: usize, hidden: usize, scale: f32, rng: &mut Rng) -> Self {
        Self {
            ln1_g: Param::constant(vec![c], 1.0),
            ln1_b: Param::constant(vec![c], 0.0),
            q_w: Param::randn(vec![c, c], scale, rng),
            q_b: Param::constant(vec![c], 0.0),
            k_w: Param::randn(vec![c, c], scale, rng),
            k_b: Param::constant(vec![c], 0.0),
            v_w: Param::randn(vec![c, c], scale, rng),
            v_b: Param::constant(vec![c], 0.0),
            o_w: Param::randn(vec![c, c], scale, rng),
            o_b: Param::constant(vec![c], 0.0),
            ln2_g: Param::constant(vec![c], 1.0),
            ln2_b: Param::constant(vec![c], 0.0),
            f1_w: Param::randn(vec![c, hidden], scale, rng),
            f1_b: Param::constant(vec![hidden], 0.0),
            f2_w: Param::randn(vec![hidden, c], scale, rng),
            f2_b: Param::constant(vec![c], 0.0),
        }
    }

    pub(in super::super) fn weights_only(&self) -> Self {
        Self {
            ln1_g: self.ln1_g.weights_only(),
            ln1_b: self.ln1_b.weights_only(),
            q_w: self.q_w.weights_only(),
            q_b: self.q_b.weights_only(),
            k_w: self.k_w.weights_only(),
            k_b: self.k_b.weights_only(),
            v_w: self.v_w.weights_only(),
            v_b: self.v_b.weights_only(),
            o_w: self.o_w.weights_only(),
            o_b: self.o_b.weights_only(),
            ln2_g: self.ln2_g.weights_only(),
            ln2_b: self.ln2_b.weights_only(),
            f1_w: self.f1_w.weights_only(),
            f1_b: self.f1_b.weights_only(),
            f2_w: self.f2_w.weights_only(),
            f2_b: self.f2_b.weights_only(),
        }
    }

    pub(in super::super) fn params_mut(&mut self) -> [&mut Param; 16] {
        [
            &mut self.ln1_g,
            &mut self.ln1_b,
            &mut self.q_w,
            &mut self.q_b,
            &mut self.k_w,
            &mut self.k_b,
            &mut self.v_w,
            &mut self.v_b,
            &mut self.o_w,
            &mut self.o_b,
            &mut self.ln2_g,
            &mut self.ln2_b,
            &mut self.f1_w,
            &mut self.f1_b,
            &mut self.f2_w,
            &mut self.f2_b,
        ]
    }

    pub(in super::super) fn params(&self) -> [&Param; 16] {
        [
            &self.ln1_g,
            &self.ln1_b,
            &self.q_w,
            &self.q_b,
            &self.k_w,
            &self.k_b,
            &self.v_w,
            &self.v_b,
            &self.o_w,
            &self.o_b,
            &self.ln2_g,
            &self.ln2_b,
            &self.f1_w,
            &self.f1_b,
            &self.f2_w,
            &self.f2_b,
        ]
    }
}
