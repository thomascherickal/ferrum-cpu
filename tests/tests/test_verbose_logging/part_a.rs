use super::*;

#[test]
fn verbose_tracing_covers_every_layer_loss_and_optimizer() {
    // One thread makes the serial matmul path the one under test here.
    std::env::set_var("FERRUM_NUM_THREADS", "1");
    assert_eq!(ferrum_core::num_threads(), 1);

    let lines: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = Arc::clone(&lines);
    set_log_sink(move |l| sink.lock().unwrap().push(l.to_string()));
    set_verbose(true);
    assert!(ferrum_core::is_verbose());
    let count = |needle: &str| {
        lines
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.contains(needle))
            .count()
    };

    trace_layers(&count);
    trace_losses_optimizers_and_ops(&count);
    let cfg = trace_end_to_end(&count);
    trace_char_generation(&count, &cfg);
}
