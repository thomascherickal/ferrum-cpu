use super::*;

impl LlamaTrainer {
    /// Start a run on `n_tokens` corpus tokens. After a checkpoint load it refuses another
    /// corpus (both ids known), batch or window, and notes changed learning-rate settings
    /// (through [`crate::verbose::log_line`]); then it records `run` for the next checkpoint.
    /// Returns the step the run's first epoch counts from: the interrupted epoch's start when
    /// it will be replayed, else the current step (a learning-rate schedule spans from there).
    pub fn begin_run(&mut self, run: &FinetuneRun, n_tokens: usize) -> Result<u64> {
        let seq = run.seq.min(self.model.cfg.context_len).max(2);
        let batch = run.batch.max(1);
        let now = RunSettings {
            batch: batch as u64,
            stride: 1,
            lr: run.lr,
            cosine: run.warmup > 0, // the warmup schedule decays by cosine
            warmup: run.warmup,
            clip: run.clip,
            weight_decay: run.weight_decay,
            dropout: run.dropout,
        };
        if let Some(note) = self.resume_check(&now, seq as u64, run.corpus_id.as_deref())? {
            crate::verbose::log_line(&note); // also reaches a GUI log sink
        }
        self.run.resumed = false;
        self.run.corpus_id = run.corpus_id.clone().or(self.run.corpus_id.take());
        self.run.settings = Some(now);
        self.run.window = Some(seq as u64);
        let steps = (n_tokens.saturating_sub(seq) + 1).div_ceil(batch);
        Ok(self
            .pending_replay(steps)
            .map_or(self.step_count(), |(s, _)| s.step))
    }

    /// After a checkpoint load: refuse another corpus, batch or window; the note to print for
    /// changed learning-rate settings or for a checkpoint without recorded settings.
    pub(super) fn resume_check(
        &self,
        now: &RunSettings,
        seq: u64,
        corpus_id: Option<&str>,
    ) -> Result<Option<String>> {
        if !self.run.resumed {
            return Ok(None);
        }
        check_corpus(self.run.corpus_id.as_deref(), corpus_id, "")?;
        let Some(was) = &self.run.settings else {
            return Ok(Some(match self.run.epoch_start {
                None => OLD_CHECKPOINT_NOTE.into(),
                Some(_) => "note: the checkpoint has no recorded corpus or training settings; \
                            they could not be checked"
                    .into(),
            }));
        };
        let note = was.compare(now)?;
        if let Some(w) = self.run.window {
            refuse_changed("seq", w, seq)?;
        }
        Ok(note)
    }

    /// The interrupted epoch a freshly loaded checkpoint replays, and the steps of it done:
    /// `None` without a recorded epoch start, or when that epoch had finished.
    pub(super) fn pending_replay(&self, steps: usize) -> Option<(EpochStart, usize)> {
        let s = self.run.epoch_start.filter(|_| self.run.replay)?;
        let done = self.step_count().saturating_sub(s.step) as usize;
        (done < steps).then_some((s, done))
    }

    /// The epoch's window order and the steps of it already done. A fresh epoch records its
    /// start (the RNG state its order is drawn from) and shuffles; the first epoch after a
    /// mid-epoch checkpoint rebuilds that epoch's order instead and skips the done steps.
    pub(crate) fn epoch_plan(
        &mut self,
        num_windows: usize,
        steps: usize,
        rng: &mut Rng,
    ) -> (Vec<usize>, usize) {
        let replay = self.pending_replay(steps);
        self.run.replay = false;
        if let Some((s, done)) = replay {
            return (Rng::from_state(s.rng).shuffled_indices(num_windows), done);
        }
        let step = self.step_count();
        let epoch = self
            .run
            .epoch_start
            .map_or(step / steps as u64, |e| e.epoch)
            + 1;
        self.run.epoch_start = Some(EpochStart {
            rng: rng.state(),
            step,
            epoch,
        });
        (rng.shuffled_indices(num_windows), 0)
    }
}
