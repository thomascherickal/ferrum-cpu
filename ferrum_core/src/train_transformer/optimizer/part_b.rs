use super::*;

impl TransformerNet {
    /// Apply one Adam update to every parameter. When a learning-rate schedule
    /// is set ([`TransformerNet::set_lr_schedule`]), the Adam learning rate for
    /// this step is taken from `schedule.lr_at(step_t)` instead of the fixed
    /// `adam.lr`.
    pub fn step(&mut self, adam: &Adam) -> Result<()> {
        self.step_t += 1;
        let t = self.step_t;
        // Adam is `Copy`; override the learning rate when scheduled and fold in
        // the net's decoupled weight decay (AdamW).
        let mut adam = *adam;
        if let Some(sched) = self.lr_schedule {
            adam.lr = sched.lr_at(t);
            vprintln!(
                "[train_transformer::step] step {t}: scheduled lr={:.6e}",
                adam.lr
            );
        }
        if self.weight_decay != 0.0 {
            adam.weight_decay = self.weight_decay;
        }
        let adam = &adam;
        self.tok_emb.step(adam, t)?;
        self.pos_emb.step(adam, t)?;
        for b in &mut self.blocks {
            for p in b.params_mut() {
                p.step(adam, t)?;
            }
        }
        self.lnf_g.step(adam, t)?;
        self.lnf_b.step(adam, t)?;
        self.head_w.step(adam, t)?;
        Ok(())
    }
}
