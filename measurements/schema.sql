-- measurements/schema.sql
-- Schema-first SQLite home for everything documenting hardware, recipes, models
-- and measurements of the moe-bundler project. No prose docs: intent lives here
-- and in the docstrings/comments of ingest.py.
--
-- Conventions:
--   * One row per real observation. Conflicting numbers from different sources
--     are NEVER silently reconciled: rows carry source_path + source_quote (and
--     baselines carry a deterministic baseline_key), so every source variant is
--     preserved side by side.
--   * Booleans are stored as INTEGER 0/1 (SQLite has no native boolean).
--   * Timestamps are ISO-8601 UTC text ("YYYY-MM-DDTHH:MM:SSZ").
--   * JSON arrays/objects are stored as TEXT (json.dumps output); *_json columns
--     are verbatim copies of harness/prehoc sub-objects so no data is flattened
--     away by the schema.
--   * Foreign keys are declared; ingest.py enables PRAGMA foreign_keys=ON on
--     every connection so ON DELETE CASCADE cleans child rows on re-ingest.
--   * Re-ingesting the same source is idempotent: natural keys / deterministic
--     keys (run_key, baseline_key, fact_key, design_id, ...) are UNIQUE and
--     upserted or delete-and-reinserted per source file.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Hardware
-- ---------------------------------------------------------------------------

-- One row per machine host alias. Hardware facts live here; observed
-- per-run arch detections live in arch_measurements (so a new run never
-- overwrites the curated facts). role_alias maps the harness --role value
-- ("rig-a"/"rig-b" = hardware-sample rigs, "dev" = non-rig verification
-- machine). host_alias is user-specific; seed uses the role label itself
-- (rig-a / rig-b / dev) so no real host name is hardcoded.
CREATE TABLE IF NOT EXISTS machines (
    host_alias TEXT PRIMARY KEY,       -- e.g. 'rig-a', 'rig-b', 'dev'
    role_alias TEXT UNIQUE,            -- 'rig-a' | 'rig-b' | 'dev'
    display_name TEXT,
    cpu_model TEXT,
    physical_cores INTEGER,
    logical_cores INTEGER,
    avx INTEGER,                       -- 0/1 observed CPU flag
    avx2 INTEGER,                      -- 0/1
    f16c INTEGER,                      -- 0/1
    fma INTEGER,                       -- 0/1
    ram_gib REAL,                      -- GiB as reported by source (free -h / meminfo)
    ram_bytes INTEGER,
    swap_gib REAL,
    numa_nodes INTEGER,
    l3_cache TEXT,
    gpu TEXT,
    vram_gib REAL,
    vram_mib INTEGER,
    compute_capability TEXT,
    driver TEXT,
    cuda_version TEXT,                 -- driver-reported CUDA version (nvidia-smi)
    cuda_toolkit TEXT,                 -- nvcc version on box
    kernel TEXT,
    os TEXT,
    governor TEXT,                     -- cpufreq scaling_governor
    disk TEXT,
    notes TEXT,
    source_path TEXT,
    updated_at TEXT
);

-- Per-run CPU detection emitted by bench/microbench.py step A. Kept separate
-- from machines so the observed flags (including the full flags_observed
-- list) are archived for every run.
CREATE TABLE IF NOT EXISTS arch_measurements (
    arch_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    machine TEXT,
    model_name TEXT,
    logical_cores INTEGER,
    avx INTEGER,
    avx2 INTEGER,
    f16c INTEGER,
    fma INTEGER,
    flags_observed_json TEXT,
    captured_at TEXT,
    source_path TEXT,
    UNIQUE(run_id)
);

-- ---------------------------------------------------------------------------
-- Models
-- ---------------------------------------------------------------------------

-- One row per model name + quant label. For Qwen4-35B-A3B the IQ3_XXS label
-- is a release name, NOT a uniform quant: the actual expert tensors are
-- per-layer mixed (see notes / extra_json / facts).
CREATE TABLE IF NOT EXISTS models (
    model_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,                -- e.g. 'Qwen4-35B-A3B-GSQ-RCO'
    quant TEXT NOT NULL,               -- e.g. 'Q4_K_S', 'IQ3_XXS', 'Q3_K_XXS'
    architecture TEXT,                 -- GGUF general.architecture ('qwen4exp')
    file_type INTEGER,                 -- GGUF general.file_type when known
    layers INTEGER,                    -- main MoE decoder layers (40)
    block_count INTEGER,               -- GGUF block_count (41; includes MTP blk.40)
    expert_count INTEGER,              -- routed experts per layer (256)
    top_k INTEGER,                     -- expert_used_count / active routed experts (8)
    shared_experts INTEGER,            -- +1 shared expert per layer
    hidden INTEGER,                    -- embedding_length / hidden size (2048)
    intermediate INTEGER,              -- expert_feed_forward_length (512)
    embedding_length INTEGER,
    expert_feed_forward_length INTEGER,
    nextn_predict_layers INTEGER,
    context_length INTEGER,
    head_count INTEGER,
    head_count_kv INTEGER,
    key_length INTEGER,
    value_length INTEGER,
    tensor_count_shard1 INTEGER,
    split_count INTEGER,
    expert_bytes_avg REAL,             -- average per-expert 3-matrix bytes
    expert_bytes_min INTEGER,
    expert_bytes_max INTEGER,
    total_expert_bytes INTEGER,        -- headline total; scope in *_scope column
    total_expert_bytes_scope TEXT,
    total_expert_bytes_40layers INTEGER,
    total_expert_bytes_41blocks INTEGER,
    per_layer_expert_bytes_min INTEGER,
    per_layer_expert_bytes_max INTEGER,
    per_layer_expert_bytes_mean REAL,
    main_shard_bytes INTEGER,
    ple_shard_bytes INTEGER,
    total_load_bytes INTEGER,
    quantization_version INTEGER,
    general_name TEXT,
    size_label TEXT,
    imatrix_file TEXT,
    imatrix_chunks_count INTEGER,
    expert_bytes_provenance TEXT,
    extra_json TEXT,                   -- extra GGUF kv / per-layer details verbatim JSON
    provenance TEXT,
    source_path TEXT,
    notes TEXT,
    UNIQUE(name, quant)
);

-- GGUF shard files (main shard(s), PLE/ngram shard, filesystem variants).
CREATE TABLE IF NOT EXISTS model_shards (
    shard_id INTEGER PRIMARY KEY,
    model_id INTEGER NOT NULL REFERENCES models(model_id) ON DELETE CASCADE,
    shard_no INTEGER,
    role TEXT,                         -- 'main' | 'ple' | 'ple-bf16-variant' | ...
    path TEXT NOT NULL,
    bytes INTEGER,
    gguf_magic TEXT,
    gguf_version INTEGER,
    tensor_count INTEGER,
    kv_count INTEGER,
    data_offset INTEGER,
    note TEXT,
    source_path TEXT,
    UNIQUE(model_id, path)
);

-- ---------------------------------------------------------------------------
-- Recipes
-- ---------------------------------------------------------------------------

-- One row per documented llama.cpp invocation configuration. Free-form flags
-- text is preserved verbatim; threads/parallel/context are the parsed knobs
-- (NULL when the source does not state one, e.g. a sweep recipe whose thread
-- count varies per point).
CREATE TABLE IF NOT EXISTS recipes (
    recipe_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    machine TEXT REFERENCES machines(host_alias),
    model TEXT,
    model_id INTEGER REFERENCES models(model_id) ON DELETE SET NULL,
    llama_cpp_commit TEXT,
    binary TEXT,
    flags TEXT,
    threads INTEGER,
    parallel INTEGER,
    context INTEGER,
    source_path TEXT,
    source_quote TEXT,
    notes TEXT,
    created_at TEXT
);

-- ---------------------------------------------------------------------------
-- Runs (bench/microbench.py invocations)
-- ---------------------------------------------------------------------------

-- One row per result.json ingestion. run_key is deterministic
-- (role|result_path|timestamp_utc|status) so re-ingesting the same file is
-- idempotent; child tables cascade-delete on re-ingest.
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY,
    run_key TEXT NOT NULL UNIQUE,
    harness TEXT,                      -- e.g. 'bench/microbench.py'
    template_path TEXT,
    result_path TEXT,
    timestamp_utc TEXT,
    machine TEXT REFERENCES machines(host_alias),
    recipe_id INTEGER REFERENCES recipes(recipe_id) ON DELETE SET NULL,
    model_id INTEGER REFERENCES models(model_id) ON DELETE SET NULL,
    status TEXT NOT NULL,              -- 'complete' | 'check_only' | other
    role TEXT,                         -- 'rig-a' | 'rig-b' | 'dev'
    check_only INTEGER,                -- 0/1 (true = steps A+B only)
    bench_threads_json TEXT,           -- bench.threads list
    concurrent_levels_json TEXT,       -- bench.concurrent list ([1,2,4] V1)
    n_predict INTEGER,
    repeats INTEGER,
    load_guard INTEGER,
    out_dir TEXT,
    prompt_chars INTEGER,
    model_path TEXT,
    ple_path TEXT,
    server_binary TEXT,
    server_flags TEXT,
    server_host TEXT,
    server_port INTEGER,
    expert_count INTEGER,
    top_k INTEGER,
    blocks INTEGER,
    -- step-C verdict + chosen step-D thread count (from sweep.memory_bound)
    sweep_concurrent_threads INTEGER,
    sweep_memory_bound_threads INTEGER,
    sweep_next_threads INTEGER,
    sweep_tg_delta_fraction REAL,
    sweep_threshold REAL,
    notes TEXT,
    ingested_at TEXT
);

-- ---------------------------------------------------------------------------
-- Bandwidth probe (step B)
-- ---------------------------------------------------------------------------

-- One row per run's peak DRAM read bandwidth summary.
CREATE TABLE IF NOT EXISTS bw_summary (
    bw_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    machine TEXT,
    gbps REAL,                         -- decimal GB/s (1e9 B/s), harness convention
    bytes_per_second REAL,
    peak_threads INTEGER,
    method TEXT,
    buffer_bytes INTEGER,
    reps INTEGER,
    checksum TEXT,                     -- stored as text: unsigned 64-bit may exceed SQLite int
    captured_at TEXT,
    source_path TEXT,
    UNIQUE(run_id)
);

-- Per-thread-count samples from the multi-threaded DRAM probe (step B).
CREATE TABLE IF NOT EXISTS bw_samples (
    sample_id INTEGER PRIMARY KEY,
    bw_id INTEGER NOT NULL REFERENCES bw_summary(bw_id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL,
    machine TEXT,
    threads INTEGER NOT NULL,
    gbps REAL,
    bytes_per_second REAL,
    UNIQUE(bw_id, threads)
);

-- ---------------------------------------------------------------------------
-- Single-request thread sweep (step C)
-- ---------------------------------------------------------------------------

-- One row per -t point of sweep_threads(). pp/tg are medians over `repeats`
-- sequential single requests; raw sample arrays and per-point metadata are
-- preserved. The sweep memory-bound verdict lives on runs.
CREATE TABLE IF NOT EXISTS thread_sweep (
    sweep_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    machine TEXT,
    row_index INTEGER,
    threads INTEGER NOT NULL,
    pp_median REAL,
    tg_median REAL,
    wall_median_s REAL,
    pp_samples_json TEXT,
    tg_samples_json TEXT,
    prompt_tokens INTEGER,
    repeats INTEGER,
    server_ready_s REAL,
    UNIQUE(run_id, threads)
);

-- ---------------------------------------------------------------------------
-- Concurrent requests (step D)
-- ---------------------------------------------------------------------------

-- One row per n in CONCURRENT_LEVELS (1/2/4) for one --parallel n server and
-- n simultaneous requests. aggregate_* are sums of per-request phase rates
-- (prefill and decode never mixed). Scaling columns compare this n against
-- the n=1 row of the same run.
CREATE TABLE IF NOT EXISTS concurrent_runs (
    conc_run_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    machine TEXT,
    n INTEGER NOT NULL,
    aggregate_pp_median REAL,
    aggregate_tg_median REAL,
    wall_median_s REAL,                -- batch wall (prefill+decode), context only
    pp_samples_json TEXT,
    tg_samples_json TEXT,
    prompt_tokens INTEGER,
    repeats INTEGER,
    server_ready_s REAL,
    scaling_baseline_n INTEGER,
    scaling_baseline_pp REAL,
    scaling_baseline_tg REAL,
    pp_vs_n1 REAL,
    tg_vs_n1 REAL,
    ideal_scaling REAL,
    UNIQUE(run_id, n)
);

-- Per-request timings from the last repeat of each concurrent_run batch
-- (verbatim `per_request` list from the harness result).
CREATE TABLE IF NOT EXISTS concurrent_per_request (
    per_req_id INTEGER PRIMARY KEY,
    conc_run_id INTEGER NOT NULL REFERENCES concurrent_runs(conc_run_id) ON DELETE CASCADE,
    run_id INTEGER NOT NULL,
    machine TEXT,
    n INTEGER NOT NULL,
    request_index INTEGER NOT NULL,
    prompt_per_second REAL,
    predicted_per_second REAL,
    wall_seconds REAL,
    prompt_tokens INTEGER,
    predicted_tokens INTEGER,
    UNIQUE(conc_run_id, request_index)
);

-- ---------------------------------------------------------------------------
-- Baselines, source variants and phase-0 sweep claims
-- ---------------------------------------------------------------------------

-- Every baseline/claim number with provenance. `locked` marks the locked V1
-- baselines; locked=0 rows carry measured sweeps, A/B experiment numbers,
-- DRAM bandwidth claims from different documents (ALL variants preserved —
-- e.g. AGENTS.md 39.21/19.53 vs orchestration.md 39.24/19.34 vs knowledge.md
-- ~39/~19), and dispatch-brief variants. baseline_key is a deterministic hash
-- of the identifying fields so re-seeding is idempotent even when threads/n
-- are NULL.
CREATE TABLE IF NOT EXISTS baselines (
    baseline_id INTEGER PRIMARY KEY,
    baseline_key TEXT NOT NULL UNIQUE,
    machine TEXT,
    model TEXT,
    quant TEXT,
    threads INTEGER,
    n INTEGER,                         -- concurrent requests (1 for single-request x)
    metric TEXT NOT NULL,              -- 'tg_tok_s' single-request decode; 'dram_read_bw_gbps'
    value REAL NOT NULL,
    unit TEXT,
    locked INTEGER NOT NULL DEFAULT 0,
    label TEXT,                        -- locked_baseline | phase0_sweep_table | ab_experiment | ...
    source_path TEXT,
    source_quote TEXT,
    recipe_id INTEGER REFERENCES recipes(recipe_id) ON DELETE SET NULL,
    note TEXT
);

-- ---------------------------------------------------------------------------
-- Pre-hoc bundle designs (prehoc/designs.json)
-- ---------------------------------------------------------------------------

-- One row per design entry (240 entries in the standard KxBxm sweep). The
-- writer deletes and re-inserts the full file on `ingest.py prehoc` so a
-- regenerated designs.json (e.g. new expert_bytes) replaces stale rows.
CREATE TABLE IF NOT EXISTS bundle_designs (
    design_id TEXT PRIMARY KEY,        -- e.g. 'cyclic_K64_B4_m8'
    source_path TEXT,
    construction TEXT,                 -- cyclic | greedy_pair | greedy_triple | random
    k INTEGER,
    b INTEGER,
    m INTEGER,
    v INTEGER,                         -- experts per layer universe (256)
    layers INTEGER,                    -- 40
    replication_r REAL,
    shortlisted INTEGER,
    pareto_frontier INTEGER,
    -- coverage
    expert_coverage_fraction REAL,
    covered_experts INTEGER,
    uncovered_experts_per_layer INTEGER,
    layer_fully_covered INTEGER,
    pair_coverage_fraction REAL,
    triple_coverage_fraction REAL,
    per_layer_cells INTEGER,
    per_layer_cells_ge1 INTEGER,
    per_layer_cells_ge1_fraction REAL,
    per_layer_count_min INTEGER,
    per_layer_count_mean REAL,
    per_layer_count_max INTEGER,
    -- multiplicity
    mult_min INTEGER,
    mult_mean REAL,
    mult_max INTEGER,
    mult_std REAL,
    -- balance
    balance_max_over_mean REAL,
    multiplicity_std REAL,
    pair_max_over_mean_all REAL,
    pair_max_over_mean_covered REAL,
    -- lambda2 (pair co-occurrence)
    lambda2_total_incidences INTEGER,
    lambda2_min_all INTEGER,
    lambda2_mean_all REAL,
    lambda2_max_all INTEGER,
    lambda2_min_covered INTEGER,
    lambda2_mean_covered REAL,
    lambda2_max_covered INTEGER,
    lambda2_covered_pairs INTEGER,
    lambda2_covered_fraction REAL,
    lambda2_universe_pairs INTEGER,
    -- lambda3 (triple co-occurrence)
    lambda3_total_incidences INTEGER,
    lambda3_min_all INTEGER,
    lambda3_mean_all REAL,
    lambda3_max_all INTEGER,
    lambda3_min_covered INTEGER,
    lambda3_mean_covered REAL,
    lambda3_max_covered INTEGER,
    lambda3_covered_triples INTEGER,
    lambda3_covered_fraction REAL,
    lambda3_universe_triples INTEGER,
    -- distinctness
    blocks_distinct INTEGER,
    bundles_distinct INTEGER,
    distinct_blocks INTEGER,
    -- RAM model
    duplication_factor REAL,
    ram_duplication_factor REAL,
    total_resident_expert_copies INTEGER,
    layer_resident_bytes INTEGER,
    total_resident_bytes INTEGER,
    base_expert_copies INTEGER,
    base_expert_bytes INTEGER,
    expert_bytes INTEGER,
    expert_bytes_is_estimate INTEGER,
    -- packaging (layer-span m)
    layer_span_m INTEGER,
    layer_groups INTEGER,
    group_sizes_json TEXT,
    physical_bundles INTEGER,
    min_layers_per_bundle INTEGER,
    max_layers_per_bundle INTEGER,
    experts_per_bundle_avg REAL,
    expert_copies_per_bundle_min INTEGER,
    expert_copies_per_bundle_max INTEGER,
    bytes_per_bundle_avg REAL,
    bundle_granularity_bytes INTEGER,
    total_resident_bytes_check REAL
);

-- ---------------------------------------------------------------------------
-- Pre-hoc chooser simulation (prehoc/sim_results.json)
-- ---------------------------------------------------------------------------

-- Meta key/value pairs from sim_results.json["meta"] (trials, seed,
-- expert_bytes, ns, priors, policies, note, ...).
CREATE TABLE IF NOT EXISTS sim_meta (
    meta_key TEXT PRIMARY KEY,
    value_json TEXT,
    source_path TEXT,
    ingested_at TEXT
);

-- Per-shortlisted-design metadata from sim_results.json["designs"][i]["design"].
CREATE TABLE IF NOT EXISTS sim_designs (
    design_id TEXT PRIMARY KEY REFERENCES bundle_designs(design_id) ON DELETE CASCADE,
    source_path TEXT,
    construction TEXT,
    k INTEGER,
    b INTEGER,
    m INTEGER,
    replication_r REAL,
    full_coverage INTEGER,
    expert_bytes INTEGER,
    trials INTEGER,
    seed INTEGER
);

-- Full per-(design, prior, n, policy) simulation statistics. Flattened key
-- means/maxes for querying plus the complete raw stat dict in stats_json.
CREATE TABLE IF NOT EXISTS sim_cells (
    cell_id INTEGER PRIMARY KEY,
    design_id TEXT NOT NULL REFERENCES bundle_designs(design_id) ON DELETE CASCADE,
    prior TEXT NOT NULL,
    n INTEGER NOT NULL,
    policy TEXT NOT NULL,
    trials INTEGER,
    bundles_touched_mean REAL,
    bundles_touched_max REAL,
    scattered_experts_mean REAL,
    units_touched_mean REAL,
    rounds_mean REAL,
    rounds_max REAL,
    working_set_bytes_mean REAL,
    useful_bytes_mean REAL,
    padding_bytes_mean REAL,
    working_set_vs_flat_mean REAL,
    working_set_vs_flat_max REAL,
    hot_bundle_row_fraction_mean REAL,
    uncovered_experts_mean REAL,
    uncovered_rows_mean REAL,
    expert_rows_computed_mean REAL,
    rows_per_touched_unit_mean REAL,
    stats_json TEXT,
    source_path TEXT,
    UNIQUE(design_id, prior, n, policy)
);

-- Per-(design, prior, n) rows-per-expert distribution + theoretical maxima.
CREATE TABLE IF NOT EXISTS sim_rows_per_expert (
    row_id INTEGER PRIMARY KEY,
    design_id TEXT NOT NULL REFERENCES bundle_designs(design_id) ON DELETE CASCADE,
    prior TEXT NOT NULL,
    n INTEGER NOT NULL,
    trials INTEGER,
    mean_distinct_experts REAL,
    min_distinct_experts INTEGER,
    max_distinct_experts INTEGER,
    mean_rows_per_expert REAL,
    max_rows_per_expert INTEGER,
    mean_fraction_experts_with_1_row REAL,
    mean_fraction_rows_on_1row_experts REAL,
    theoretical_max_distinct_experts INTEGER,
    theoretical_max_rows_per_expert INTEGER,
    histogram_fraction_json TEXT,
    raw_json TEXT,
    source_path TEXT,
    UNIQUE(design_id, prior, n)
);

-- Per-(design, n) analytic worst-case bounds.
CREATE TABLE IF NOT EXISTS sim_worst_case (
    worst_id INTEGER PRIMARY KEY,
    design_id TEXT NOT NULL REFERENCES bundle_designs(design_id) ON DELETE CASCADE,
    n INTEGER NOT NULL,
    flat_working_set_bytes_max INTEGER,
    bundle_bundles_touched_max INTEGER,
    bundle_rounds_max INTEGER,
    bundle_working_set_bytes_max INTEGER,
    full_coverage_design INTEGER,
    raw_json TEXT,
    source_path TEXT,
    UNIQUE(design_id, n)
);

-- Aggregate design x policy summary computed from sim_cells (mean/max across
-- all prior x n cells): bundles/rounds/WSet-vs-flat/hot fraction/padding/
-- uncovered. Mirrors the aggregate table in reports/phase0-sim.md.
CREATE TABLE IF NOT EXISTS sim_summary (
    summary_id INTEGER PRIMARY KEY,
    design_id TEXT NOT NULL REFERENCES bundle_designs(design_id) ON DELETE CASCADE,
    policy TEXT NOT NULL,
    cell_count INTEGER,
    bundles_mean REAL,
    bundles_max REAL,
    rounds_mean REAL,
    rounds_max REAL,
    wset_vs_flat_mean REAL,
    wset_vs_flat_max REAL,
    hot_fraction_mean REAL,
    padding_bytes_mean REAL,
    padding_mib_mean REAL,
    uncovered_mean REAL,
    source_path TEXT,
    UNIQUE(design_id, policy)
);

-- ---------------------------------------------------------------------------
-- Curated facts (verbatim quotes) and artifacts
-- ---------------------------------------------------------------------------

-- Verbatim quotes from repo/report files with topic + machine provenance.
-- fact_key is a deterministic hash so re-seeding never duplicates a quote.
-- Every quote is verified to be an exact substring of source_path by seed().
CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY,
    fact_key TEXT NOT NULL UNIQUE,
    topic TEXT,
    machine TEXT,
    source_path TEXT NOT NULL,
    source_quote TEXT NOT NULL,
    note TEXT,
    ingested_at TEXT
);

-- Files ingested/referenced, with sha256 at ingest time. bench-result and
-- prehoc update the artifact row on every ingest; seed records the curated
-- report/source files.
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,         -- repo-relative when inside the repo, else absolute
    kind TEXT,                         -- schema | json-data | markdown-report | python-source | ...
    sha256 TEXT,
    size_bytes INTEGER,
    note TEXT,
    ingested_at TEXT
);

-- ---------------------------------------------------------------------------
-- Query-friendly indexes
-- ---------------------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_arch_run ON arch_measurements(run_id);
CREATE INDEX IF NOT EXISTS idx_bw_samples_run ON bw_samples(run_id, threads);
CREATE INDEX IF NOT EXISTS idx_sweep_run ON thread_sweep(run_id, threads);
CREATE INDEX IF NOT EXISTS idx_concurrent_run ON concurrent_runs(run_id, n);
CREATE INDEX IF NOT EXISTS idx_per_request_run ON concurrent_per_request(run_id, n);
CREATE INDEX IF NOT EXISTS idx_runs_machine ON runs(machine);
CREATE INDEX IF NOT EXISTS idx_runs_role ON runs(role);
CREATE INDEX IF NOT EXISTS idx_baselines_machine_metric ON baselines(machine, metric);
CREATE INDEX IF NOT EXISTS idx_baselines_locked ON baselines(locked);
CREATE INDEX IF NOT EXISTS idx_designs_kbm ON bundle_designs(k, b, m);
CREATE INDEX IF NOT EXISTS idx_designs_shortlisted ON bundle_designs(shortlisted);
CREATE INDEX IF NOT EXISTS idx_sim_cells_design ON sim_cells(design_id, prior, n, policy);
CREATE INDEX IF NOT EXISTS idx_sim_summary_design ON sim_summary(design_id);
CREATE INDEX IF NOT EXISTS idx_facts_topic ON facts(topic);
CREATE INDEX IF NOT EXISTS idx_facts_source ON facts(source_path);
CREATE INDEX IF NOT EXISTS idx_shards_model ON model_shards(model_id);
