use super::*;

/// Build a report from measured numbers (pure; no Tauri runtime needed).
/// `gemm_single` is single-thread GFLOP/s; aggregate throughput uses `threads`
/// (the engine's worker-pool size — what actually runs), not the hardware core
/// count. Training/eval param bounds are the **min of the compute bound and the
/// memory bound**, so a machine with plenty of FLOPs but little RAM is not told
/// it can train a model that won't fit.
pub(super) fn assemble_report(
    cpu: String,
    cores: usize,
    threads: usize,
    mem_total: u64,
    mem_avail: u64,
    bw_bytes_per_s: f64,
    gemm_single: f64,
) -> CapabilityReport {
    let gflops = gemm_single * threads.max(1) as f64;
    let train_mem = mem_bound_params(mem_avail, TRAIN_BYTES_PER_PARAM);
    let eval_mem = mem_bound_params(mem_avail, EVAL_BYTES_PER_PARAM);
    CapabilityReport {
        cpu,
        cores,
        threads,
        mem_total,
        mem_avail,
        mem_bw_gbps: bw_bytes_per_s / 1e9,
        gemm_gflops: gflops,
        infer_int4: infer_max_params(bw_bytes_per_s, BPP_INT4)
            .min(load_cap_params(mem_avail, BPP_INT4)),
        infer_int8: infer_max_params(bw_bytes_per_s, BPP_INT8)
            .min(load_cap_params(mem_avail, BPP_INT8)),
        infer_f32: infer_max_params(bw_bytes_per_s, BPP_F32)
            .min(load_cap_params(mem_avail, BPP_F32)),
        train_chinchilla: train_max_chinchilla(gflops).min(train_mem),
        train_fixed1b: train_max_fixed(gflops).min(train_mem),
        test_eval: test_max_params(gflops).min(eval_mem),
        load_int4: load_max_params(mem_avail, BPP_INT4),
        load_int8: load_max_params(mem_avail, BPP_INT8),
        load_f32: load_max_params(mem_avail, BPP_F32),
        finetune_lo: train_max_on_corpus(gflops, FINETUNE_TOKENS_LO).min(train_mem),
        finetune_hi: train_max_on_corpus(gflops, FINETUNE_TOKENS_HI).min(train_mem),
        target_toks: TARGET_TOKS,
        train_hours: TRAIN_SECS / 3600.0,
        eval_tokens: EVAL_TOKENS,
        fixed_train_tokens: FIXED_TRAIN_TOKENS,
        chinchilla_ratio: CHINCHILLA_RATIO,
        finetune_tokens_lo: FINETUNE_TOKENS_LO,
        finetune_tokens_hi: FINETUNE_TOKENS_HI,
        load_fraction: LOAD_FRACTION,
    }
}

/// Micro-benchmark the host and return capability bounds. Polled on demand by
/// the "Capable" tab.
#[tauri::command]
pub fn capability_report(state: State<'_, AppState>) -> Result<CapabilityReport, CmdError> {
    // Snapshot machine facts under the shared sysinfo lock, then release it.
    let (cpu, cores, mem_total, mem_avail) = {
        let mut sys = crate::infra::lock(&state.sys);
        // Ensure the CPU list is populated before reading it; otherwise `cpus()`
        // can be empty (→ cores = 0 → all GFLOP-derived bounds collapse to 0).
        sys.refresh_cpu_all();
        sys.refresh_memory();
        let cpu = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("unknown CPU")
            .to_string();
        (
            cpu,
            sys.cpus().len(),
            sys.total_memory(),
            sys.available_memory(),
        )
    };
    // `cores` is the live sysinfo hardware CPU count; `threads` is the engine's
    // parallel pool size (`ferrum_core::num_threads()`) — the two can differ.
    let threads = ferrum_core::num_threads();

    let (bw, gemm_single) = (measure_mem_bandwidth(), measure_gemm_gflops());
    let r = assemble_report(cpu, cores, threads, mem_total, mem_avail, bw, gemm_single);
    record_bench(&state.bench, gemm_single, bw, !cfg!(debug_assertions));
    Ok(r)
}
