"""Workstream B: chooser simulator over synthetic per-layer routing priors.

This is a model, not a measurement.  It simulates one per-layer active batch of
n tokens, each with an exact top-8 routed expert set, under four synthetic priors,
and scores a set of chooser policies against the current flat `mul_mat_id`
semantics (all exact experts grouped once, no bundles).

Metric definitions
------------------
* bundles_touched : distinct bundle copies read on the layer (0 for flat; flat's
                    scattered reads are reported separately as scattered_experts).
* rounds          : chooser iterations/bundle reads (flat = 1; bundle chooser =
                    one per chosen bundle + 1 flat fallback round if any pending
                    expert is uncovered by all bundles).
* working_set_bytes : bytes spanned by the chosen units on the layer.
                    flat      -> |U| * expert_bytes (exact scattered experts)
                    bundle    -> touched_bundles * K * expert_bytes
                                 + uncovered_experts * expert_bytes
                  (the contiguous K-expert span per touched bundle is the model's
                  locality/streaming unit; useful_bytes = |U| * expert_bytes is
                  the exact-compute bytes, padding_bytes is the difference).
* hot_bundle_row_fraction : fraction of computed (token, slot) rows served by the
                    single hottest chosen unit (bundle for bundle policies, single
                    expert for flat).
* rows_per_expert : distribution of row counts per distinct exact expert in the
                    active batch (property of the routing batch, independent of
                    the chooser; also reported per bundle).

Prior definitions
-----------------
* uniform      : 8 distinct experts drawn uniformly without replacement per token.
* zipf         : 8 distinct experts drawn without replacement from p_i ~ 1/(i+1)^1.0.
* clustered    : 16 clusters of 16 experts; each batch has one hot cluster and each
                 token draws 8 experts from the hot cluster with prob 0.7 (else a
                 uniform random cluster); correlates tokens and clusters their sets.
* adversarial  : max-spread adversary constructed against the design: union of
                 8n distinct experts (so every expert has 1 row) ordered round-robin
                 across bundles to touch as many distinct bundles as possible.

Router weights: synthetic positive weights exp(N(0, 0.6)) normalised over the 8
top experts of each token (used only by the greedy_weight policy).
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from functools import lru_cache

from . import constants as C
from . import designs as D

PRIORS = ("uniform", "zipf", "clustered", "adversarial")
POLICIES = ("flat", "greedy_count", "greedy_weight")

# Zipf prior parameters (fixed, documented)
ZIPF_S = 1.0
_ZIPF_WEIGHTS = [1.0 / ((i + 1) ** ZIPF_S) for i in range(C.NUM_EXPERTS)]
_ZIPF_CUM = []
_acc = 0.0
for _w in _ZIPF_WEIGHTS:
    _acc += _w
    _ZIPF_CUM.append(_acc)
_ZIPF_TOTAL = _acc

# Clustered prior parameters
CLUSTER_COUNT = 16
CLUSTER_SIZE = C.NUM_EXPERTS // CLUSTER_COUNT  # 16
CLUSTER_HOT_PROB = 0.7


# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

def _sample_weights(rng, k=C.TOP_K):
    raw = [math.exp(rng.gauss(0.0, 0.6)) for _ in range(k)]
    s = sum(raw)
    return [x / s for x in raw]


def _zipf_pick8(rng):
    chosen = []
    seen = set()
    while len(chosen) < C.TOP_K:
        x = rng.random() * _ZIPF_TOTAL
        idx = bisect_right(_ZIPF_CUM, x)
        if idx >= C.NUM_EXPERTS:
            idx = C.NUM_EXPERTS - 1
        if idx in seen:
            continue
        seen.add(idx)
        chosen.append(idx)
    return chosen


def expert_membership(blocks, v=C.NUM_EXPERTS):
    """Return list of length v: bundle indices containing each expert."""
    member = [[] for _ in range(v)]
    for b, blk in enumerate(blocks):
        for e in blk:
            if 0 <= e < v:
                member[e].append(b)
    return member


@lru_cache(maxsize=None)
def _adversarial_pool_cached(blocks_tuple, v):
    """Order experts into chunks of TOP_K that maximally spread across bundles.

    Each chunk greedily picks the unused expert adding the most not-yet-touched
    bundles, then balances bundle usage within the chunk.  Concatenating chunks
    means any 8n-expert adversary window (prefix of chunks/tokens) touches as
    many distinct bundles as possible, and each expert has 1 row.
    """
    blocks = blocks_tuple
    member = expert_membership(blocks, v)
    B = len(blocks)
    unused = set(range(v))
    pool = []
    chunk_size = max(1, C.TOP_K)
    while unused:
        usage = [0] * B
        for _ in range(chunk_size):
            if not unused:
                break
            best_e = None
            best_key = None
            for e in unused:
                mem = member[e]
                if not mem:
                    new = 0
                    usage_sum = 0
                    max_usage = 0
                else:
                    new = sum(1 for b in mem if usage[b] == 0)
                    usage_sum = sum(usage[b] for b in mem)
                    max_usage = max(usage[b] for b in mem)
                key = (new, -usage_sum, -max_usage, -e)
                if best_key is None or key > best_key:
                    best_key = key
                    best_e = e
            unused.remove(best_e)
            pool.append(best_e)
            for b in member[best_e]:
                usage[b] += 1
    return tuple(pool)


def adversarial_pool(blocks, v=C.NUM_EXPERTS):
    bt = tuple(tuple(sorted(int(e) for e in blk)) for blk in blocks)
    return list(_adversarial_pool_cached(bt, int(v)))


def sample_batch(prior: str, n: int, rng, blocks=None):
    """Return n tokens; each token is a list of 8 (expert_id, weight) pairs."""
    if prior not in PRIORS:
        raise ValueError(f"unknown prior: {prior!r}")
    if prior == "uniform":
        sets = [rng.sample(range(C.NUM_EXPERTS), C.TOP_K) for _ in range(n)]
    elif prior == "zipf":
        sets = [_zipf_pick8(rng) for _ in range(n)]
    elif prior == "clustered":
        hot = rng.randrange(CLUSTER_COUNT)
        sets = []
        for _ in range(n):
            if rng.random() < CLUSTER_HOT_PROB:
                c = hot
            else:
                c = rng.randrange(CLUSTER_COUNT)
            base = c * CLUSTER_SIZE
            pool = range(base, base + CLUSTER_SIZE)
            sets.append(rng.sample(pool, C.TOP_K))
    elif prior == "adversarial":
        if blocks is None:
            raise ValueError("adversarial prior requires blocks=")
        pool = adversarial_pool(blocks, C.NUM_EXPERTS)
        offset = rng.randrange(C.NUM_EXPERTS)
        m = n * C.TOP_K
        flat = [pool[(offset + i) % C.NUM_EXPERTS] for i in range(m)]
        sets = [flat[i * C.TOP_K:(i + 1) * C.TOP_K] for i in range(n)]
    else:  # pragma: no cover
        raise ValueError(prior)
    batch = []
    for ids in sets:
        weights = _sample_weights(rng, len(ids))
        batch.append([(int(e), float(w)) for e, w in zip(ids, weights)])
    return batch


# ---------------------------------------------------------------------------
# Batch aggregation and per-expert row stats
# ---------------------------------------------------------------------------

def aggregate_rows(batch):
    """Collapse a token batch to per-expert rows and summed router weights."""
    experts = {}
    for tok in batch:
        for e, w in tok:
            d = experts.get(e)
            if d is None:
                experts[e] = {"rows": 1, "weight": float(w)}
            else:
                d["rows"] += 1
                d["weight"] += float(w)
    return experts


def rows_per_expert_stats(experts):
    counts = [v["rows"] for v in experts.values()]
    n = len(counts)
    total_rows = sum(counts)
    hist = {}
    for c in counts:
        hist[c] = hist.get(c, 0) + 1
    ones = hist.get(1, 0)
    return {
        "distinct_experts": n,
        "rows_total": total_rows,
        "min_rows": min(counts) if counts else 0,
        "max_rows": max(counts) if counts else 0,
        "mean_rows_per_expert": (total_rows / n) if n else 0.0,
        "fraction_experts_with_1_row": (ones / n) if n else 0.0,
        "fraction_rows_on_1row_experts": (ones / total_rows) if total_rows else 0.0,
        "histogram": hist,
    }


# ---------------------------------------------------------------------------
# Chooser policies
# ---------------------------------------------------------------------------

def evaluate_chooser(blocks, experts, policy="greedy_count",
                     expert_bytes=C.DEFAULT_EXPERT_BYTES, K=None):
    """Evaluate one chooser policy on one layer's active batch.

    blocks  : iterable of B blocks (expert id collections); for *one layer*.
    experts : dict expert_id -> {"rows": int, "weight": float}.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")
    blocks = [tuple(blk) for blk in blocks]
    B = len(blocks)
    if K is None:
        K = len(blocks[0]) if blocks else 0
    total_rows = sum(v["rows"] for v in experts.values())
    n_experts = len(experts)

    if policy == "flat":
        hottest = max((v["rows"] for v in experts.values()), default=0)
        working = n_experts * expert_bytes
        return {
            "policy": policy,
            "bundles_touched": 0,
            "scattered_experts": n_experts,
            "units_touched": n_experts,
            "rounds": 1,
            "round_order": [],
            "assignment": {e: "flat" for e in experts},
            "bundle_rows": {},
            "working_set_bytes": working,
            "useful_bytes": working,
            "padding_bytes": 0,
            "hot_bundle_row_fraction": (hottest / total_rows) if total_rows else 0.0,
            "expert_rows_computed": total_rows,
            "uncovered_experts": 0,
            "uncovered_rows": 0,
        }

    # membership restricted to the experts present in this batch
    expert_bundles = {e: [] for e in experts}
    for b, blk in enumerate(blocks):
        for e in blk:
            if e in expert_bundles:
                expert_bundles[e].append(b)

    pending = dict(experts)
    cov_count = [0] * B
    cov_weight = [0.0] * B
    for e, info in pending.items():
        for b in expert_bundles[e]:
            cov_count[b] += 1
            cov_weight[b] += info["weight"]

    round_order = []
    assignment = {}
    bundle_rows = {}

    while pending:
        best_b = -1
        best_key = None
        for b in range(B):
            c = cov_count[b]
            if c <= 0:
                continue
            if policy == "greedy_count":
                key = (c, cov_weight[b], -b)
            else:  # greedy_weight
                key = (cov_weight[b], c, -b)
            if best_key is None or key > best_key:
                best_key = key
                best_b = b
        if best_b < 0:
            break
        round_order.append(best_b)
        covered = [e for e in blocks[best_b] if e in pending]
        rows_b = 0
        for e in covered:
            info = pending.pop(e)
            rows_b += info["rows"]
            assignment[e] = best_b
            for b2 in expert_bundles[e]:
                cov_count[b2] -= 1
                cov_weight[b2] -= info["weight"]
        bundle_rows[best_b] = bundle_rows.get(best_b, 0) + rows_b

    uncovered = list(pending.keys())
    uncovered_rows = 0
    for e in uncovered:
        info = pending[e]
        assignment[e] = "flat"
        uncovered_rows += info["rows"]

    rounds = len(round_order) + (1 if uncovered else 0)
    touched = len(round_order)
    working = touched * K * expert_bytes + len(uncovered) * expert_bytes
    useful = n_experts * expert_bytes
    hottest = max(bundle_rows.values(), default=0)
    if uncovered:
        # fallback scattered experts compete for the hottest single-unit read
        max_fallback_rows = max((pending[e]["rows"] for e in uncovered), default=0)
        hottest = max(hottest, max_fallback_rows)

    return {
        "policy": policy,
        "bundles_touched": touched,
        "scattered_experts": n_experts,
        "units_touched": touched,
        "rounds": rounds,
        "round_order": round_order,
        "assignment": assignment,
        "bundle_rows": bundle_rows,
        "working_set_bytes": working,
        "useful_bytes": useful,
        "padding_bytes": working - useful,
        "hot_bundle_row_fraction": (hottest / total_rows) if total_rows else 0.0,
        "expert_rows_computed": total_rows,
        "uncovered_experts": len(uncovered),
        "uncovered_rows": uncovered_rows,
    }


# ---------------------------------------------------------------------------
# Simulation driver
# ---------------------------------------------------------------------------

def _agg(vals):
    vals = sorted(float(v) for v in vals)
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(vals) / n
    median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    p95 = vals[max(0, math.ceil(0.95 * n) - 1)]
    var = sum((x - mean) ** 2 for x in vals) / n
    return {
        "mean": round(mean, 6),
        "median": round(median, 6),
        "p95": round(p95, 6),
        "min": round(vals[0], 6),
        "max": round(vals[-1], 6),
        "std": round(math.sqrt(var), 6),
    }


def simulate_design(design, ns=(1, 2, 4, 8, 16), priors=PRIORS,
                    policies=POLICIES, trials=500, seed=20261230,
                    expert_bytes=C.DEFAULT_EXPERT_BYTES, blocks=None):
    """Simulate chooser policies over one bundle design.

    `design` is a design entry dict from designs.analyze_blocks (must have K, B,
    construction; m is recorded but per-layer simulation is m-invariant).
    """
    K = int(design["K"])
    B = int(design["B"])
    construction = design["construction"]
    if blocks is None:
        blocks = D.construct_blocks(construction, K, B, seed=design.get("seed", 0))
    blocks = [tuple(blk) for blk in blocks]

    metric_names = (
        "bundles_touched", "scattered_experts", "units_touched", "rounds",
        "working_set_bytes", "useful_bytes", "padding_bytes",
        "working_set_vs_flat", "hot_bundle_row_fraction",
        "uncovered_experts", "uncovered_rows",
        "expert_rows_computed", "rows_per_touched_unit",
    )
    raw = {}
    for prior in priors:
        for n in ns:
            for policy in policies:
                raw[(prior, n, policy)] = {m: [] for m in metric_names}

    rpe_trials = {}
    hist_accum = {}
    for prior in priors:
        for n in ns:
            rpe_acc = {
                "distinct": [], "max_rows": [], "mean_rows": [],
                "frac_1row_experts": [], "frac_rows_on_1row": [],
            }
            hist_tot = {}
            for t in range(trials):
                p_idx = PRIORS.index(prior)
                n_idx = list(ns).index(n)
                t_seed = (int(seed) * 1_000_003 + p_idx * 100_003
                          + n_idx * 1_007 + t * 17 + 3)
                rng = random.Random(t_seed)
                batch = sample_batch(prior, n, rng,
                                     blocks=blocks if prior == "adversarial" else None)
                experts = aggregate_rows(batch)
                stats = rows_per_expert_stats(experts)
                rpe_acc["distinct"].append(stats["distinct_experts"])
                rpe_acc["max_rows"].append(stats["max_rows"])
                rpe_acc["mean_rows"].append(stats["mean_rows_per_expert"])
                rpe_acc["frac_1row_experts"].append(stats["fraction_experts_with_1_row"])
                rpe_acc["frac_rows_on_1row"].append(stats["fraction_rows_on_1row_experts"])
                for c, cnt in stats["histogram"].items():
                    hist_tot[c] = hist_tot.get(c, 0) + cnt
                for policy in policies:
                    res = evaluate_chooser(blocks, experts, policy=policy,
                                           expert_bytes=expert_bytes, K=K)
                    total_rows = res["expert_rows_computed"]
                    units = res["units_touched"]
                    flat_ws = len(experts) * expert_bytes
                    for m in metric_names:
                        if m == "rows_per_touched_unit":
                            val = total_rows / units if units else 0.0
                        elif m == "working_set_vs_flat":
                            val = (res["working_set_bytes"] / flat_ws) if flat_ws else 0.0
                        else:
                            val = res[m]
                        raw[(prior, n, policy)][m].append(val)
            total_inst = sum(hist_tot.values())
            rpe_trials[(prior, n)] = {
                "trials": trials,
                "mean_distinct_experts": round(sum(rpe_acc["distinct"]) / trials, 6),
                "min_distinct_experts": min(rpe_acc["distinct"]),
                "max_distinct_experts": max(rpe_acc["distinct"]),
                "mean_rows_per_expert": round(sum(rpe_acc["mean_rows"]) / trials, 6),
                "max_rows_per_expert": max(rpe_acc["max_rows"]),
                "mean_fraction_experts_with_1_row": round(
                    sum(rpe_acc["frac_1row_experts"]) / trials, 6),
                "mean_fraction_rows_on_1row_experts": round(
                    sum(rpe_acc["frac_rows_on_1row"]) / trials, 6),
                "histogram_fraction": {
                    int(k): round(v / total_inst, 6)
                    for k, v in sorted(hist_tot.items())
                },
                "theoretical_max_distinct_experts": min(n * C.TOP_K, C.NUM_EXPERTS),
                "theoretical_max_rows_per_expert": n * C.TOP_K,
            }

    by_key = {}
    for key, metrics in raw.items():
        by_key[key] = {"trials": trials}
        for m, vals in metrics.items():
            by_key[key][m] = _agg(vals)

    # Theoretical worst-case bounds for bundle policies on this design
    cov = design.get("coverage", {})
    uncovered_max_available = cov.get("uncovered_experts_per_layer", 0)
    full_cov = cov.get("layer_fully_covered", False)
    max_member = design.get("multiplicity", {}).get("max")
    if max_member is None:
        max_member = K
    worst = {}
    for n in ns:
        union_max = min(n * C.TOP_K, C.NUM_EXPERTS)
        max_touched = min(B, union_max * max_member)
        worst[n] = {
            "flat_working_set_bytes_max": union_max * expert_bytes,
            "bundle_bundles_touched_max": max_touched,
            "bundle_rounds_max": max_touched + (0 if full_cov else 1),
            "bundle_working_set_bytes_max": (
                B * K * expert_bytes
                + (0 if full_cov else min(union_max, uncovered_max_available) * expert_bytes)
            ),
            "full_coverage_design": bool(full_cov),
        }

    return {
        "design": {
            "construction": construction,
            "K": K,
            "B": B,
            "m": design.get("m"),
            "replication_r": design.get("replication_r", B * K / C.NUM_EXPERTS),
            "full_coverage": bool(full_cov),
            "expert_bytes": expert_bytes,
        },
        "trials": trials,
        "seed": seed,
        "ns": list(ns),
        "priors": list(priors),
        "policies": list(policies),
        "by_prior_n_policy": by_key,
        "rows_per_expert": rpe_trials,
        "theoretical_worst_case": worst,
    }


def simulate_designs(design_list, ns=(1, 2, 4, 8, 16), priors=PRIORS,
                     policies=POLICIES, trials=500, seed=20261230,
                     expert_bytes=C.DEFAULT_EXPERT_BYTES):
    results = []
    for design in design_list:
        # Common random numbers: same base seed -> identical synthetic batches
        # for every design, so design comparisons are paired and fair.
        res = simulate_design(
            design, ns=ns, priors=priors, policies=policies, trials=trials,
            seed=seed, expert_bytes=expert_bytes,
        )
        res["design"]["design_id"] = "%s_K%d_B%d_m%s_r%s" % (
            design["construction"], design["K"], design["B"],
            design.get("m"),
            design.get("replication_r", design["B"] * design["K"] / C.NUM_EXPERTS),
        )
        results.append(res)
    return results
