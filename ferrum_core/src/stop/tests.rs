use super::*;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ferrum_stop_{name}_{}", std::process::id()))
}

#[test]
fn default_never_stops() {
    assert_eq!(StopCondition::default().should_stop(), None);
    assert_eq!(StopCondition::none().stopped(), None);
}

#[test]
fn deadline_fires_after_the_budget() {
    let long = StopCondition::none().with_deadline(Duration::from_secs(3600));
    assert_eq!(long.should_stop(), None);
    let zero = StopCondition::none().with_deadline(Duration::ZERO);
    assert_eq!(zero.should_stop(), Some(StopCause::TimeBudget));
    // Fractional budgets work.
    let tiny = StopCondition::none().with_deadline(Duration::from_secs_f64(0.02));
    assert_eq!(tiny.should_stop(), None);
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(tiny.should_stop(), Some(StopCause::TimeBudget));
}

#[test]
fn stop_file_fires_while_it_exists_and_clears() {
    let p = tmp("file");
    let _ = std::fs::remove_file(&p);
    assert_eq!(StopCondition::none().stop_file(), None);
    let c = StopCondition::none().with_stop_file(&p);
    assert_eq!(c.stop_file(), Some(p.as_path()));
    assert_eq!(c.should_stop(), None);
    std::fs::write(&p, b"").unwrap();
    assert_eq!(c.should_stop(), Some(StopCause::StopFile));
    c.clear_stop_file();
    assert_eq!(c.should_stop(), None);
    c.clear_stop_file(); // already gone: no panic
}

#[test]
fn cancel_flag_is_shared_across_clones_and_wins() {
    let c = StopCondition::none().with_deadline(Duration::ZERO);
    let c2 = c.clone();
    assert_eq!(c.should_stop(), Some(StopCause::TimeBudget));
    c2.cancel_flag().store(true, Ordering::Relaxed);
    assert_eq!(c.should_stop(), Some(StopCause::Cancelled));
    let own = Arc::new(AtomicBool::new(false));
    let d = StopCondition::none().with_cancel(own.clone());
    assert_eq!(d.should_stop(), None);
    own.store(true, Ordering::Relaxed);
    assert_eq!(d.should_stop(), Some(StopCause::Cancelled));
}

#[test]
fn stop_record_is_shared_and_equality_follows_the_flag() {
    let c = StopCondition::none();
    let c2 = c.clone();
    c.note_stop(StopCause::StopFile, 9);
    assert_eq!(c2.stopped(), Some((StopCause::StopFile, 9)));
    c.clear_record();
    assert_eq!(c2.stopped(), None);
    c.note_stop(StopCause::StopFile, 9);
    assert_eq!(c, c2);
    assert_ne!(c, StopCondition::none());
    assert_eq!(StopCause::Cancelled.to_string(), "cancelled");

    let m = std::sync::Mutex::new(42);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _g = m.lock().unwrap();
        panic!("poisoning");
    }));
    assert_eq!(*lock_mutex(&m), 42);
}
