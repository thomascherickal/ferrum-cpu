use super::*;

#[test]
fn one_slot_per_kind_freed_on_drop() {
    let jobs = Jobs::default();
    let train = jobs.start(Job::Train).unwrap();
    let e = jobs.start(Job::Train).err().unwrap();
    assert_eq!(e, "a training job is already running");
    // Other kinds are independent.
    let gen = jobs.start(Job::Generate).unwrap();
    drop(gen);
    assert!(jobs.start(Job::Generate).is_ok());
    drop(train);
    assert!(jobs.start(Job::Train).is_ok());
}

#[test]
fn cancel_sets_the_flag_of_the_running_job_only() {
    let jobs = Jobs::default();
    assert!(!jobs.cancel(Job::Export), "nothing running");
    let export = jobs.start(Job::Export).unwrap();
    let run = jobs.start(Job::Run).unwrap();
    assert!(!export.cancelled());
    assert!(jobs.cancel(Job::Export));
    assert!(export.cancelled());
    assert!(!run.cancelled(), "other kinds are untouched");
    // A new job of the same kind starts clean once the old one is gone.
    drop(export);
    assert!(!jobs.start(Job::Export).unwrap().cancelled());
}

#[test]
fn a_panicking_task_still_frees_its_slot() {
    let jobs = Jobs::default();
    let j = jobs.clone();
    let r = std::thread::spawn(move || {
        let _guard = j.start(Job::Evaluate).unwrap();
        panic!("boom");
    })
    .join();
    assert!(r.is_err());
    assert!(jobs.start(Job::Evaluate).is_ok());
}

#[test]
fn every_kind_says_what_is_already_running() {
    let jobs = Jobs::default();
    let kinds = [
        (Job::Train, "a training job"),
        (Job::Finetune, "a fine-tuning job"),
        (Job::Export, "an export job"),
        (Job::Generate, "a generation job"),
        (Job::Evaluate, "an evaluation job"),
        (Job::Run, "a GGUF run"),
        (Job::Prepare, "a dataset preparation"),
        (Job::RuntimeExport, "an Ollama / LM Studio export"),
        (Job::Tokenize, "a tokenizing job"),
        (Job::Serve, "a model server"),
    ];
    let _held: Vec<_> = kinds.iter().map(|(k, _)| jobs.start(*k).unwrap()).collect();
    for (kind, noun) in kinds {
        assert_eq!(
            jobs.start(kind).err().unwrap(),
            format!("{noun} is already running")
        );
    }
}

#[test]
fn kinds_use_the_names_the_ui_sends() {
    for (name, kind) in [
        ("train", Job::Train),
        ("finetune", Job::Finetune),
        ("export", Job::Export),
        ("generate", Job::Generate),
        ("evaluate", Job::Evaluate),
        ("run", Job::Run),
        ("prepare", Job::Prepare),
        ("runtime_export", Job::RuntimeExport),
        ("tokenize", Job::Tokenize),
        ("serve", Job::Serve),
    ] {
        let k: Job = serde_json::from_value(serde_json::json!(name)).unwrap();
        assert_eq!(k, kind);
    }
    assert!(serde_json::from_value::<Job>(serde_json::json!("nonsense")).is_err());
}
