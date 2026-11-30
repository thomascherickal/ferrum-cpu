use super::*;

#[test]
fn the_first_signal_sets_the_flag_and_the_second_asks_to_exit() {
    let f = AtomicBool::new(false);
    assert!(!handle_interrupt(&f));
    assert!(handle_interrupt(&f));
}

#[test]
fn only_the_two_training_commands_want_the_handler() {
    for c in ["train", "finetune-gguf", "finetune"] {
        assert!(wants_handler(c), "{c}");
    }
    for c in [
        "run", "generate", "run-gguf", "eval", "prepare", "tokenize", "info", "",
    ] {
        assert!(!wants_handler(c), "{c}");
    }
}

// The one test that installs the real handler in this test process; it never sets the
// flag, so the stop conditions other tests build stay unaffected.
#[test]
fn install_is_once_per_process_and_returns_the_same_clear_flag() {
    let a = install().unwrap();
    let b = install().unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert!(Arc::ptr_eq(&a, &installed().unwrap()));
    assert!(!is_set());
    assert_eq!(EXIT_STATUS, 128 + 2);
}
