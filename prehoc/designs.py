"""Workstream A: routing-independent block-family generator + exact analyzer.

Bundle model (locked interpretation, see reports/phase0-designs.md):

* A *block* is a K-subset of the 256 routed experts of a single layer.
* A *layer design* is B blocks of size K on one layer; per-expert replication is
  r = B*K/256 (also the RAM duplication factor of the full 40-layer bundle set).
* The 40 decoder layers are partitioned into G = ceil(40/m) contiguous layer groups.
  Each layer group contains B physical *bundles*; each bundle spans all layers of
  its group and carries one K-expert block per layer (layer-local tensors).
  Total physical bundles = B * G; total resident expert copies = B*K*40,
  independent of m; total resident bytes = B*K*40 * expert_bytes.
* The same combinatorial block family is placed on every layer (independently
  permuted per layer), so per-layer multiplicity / lambda_2 / lambda_3 statistics
  are identical on all 40 layers.  The analyzer reports the exact per-layer values.

Constructions:
* cyclic        - cyclic development of a balanced base block over Z_256.
* greedy_pair   - greedy covering: minimise expert multiplicity, then existing
                  pairwise co-occurrences (maximise newly covered pairs).
* greedy_triple - same, with triple co-occurrence as an additional objective.
* random        - balanced-random baseline (distinct random K-subsets).
"""

from __future__ import annotations

import copy
import itertools
import math
import random
from functools import lru_cache

from . import constants as C

CONSTRUCTIONS = ("cyclic", "greedy_pair", "greedy_triple", "random")


def _round(x, nd=12):
    return round(float(x), nd)


def _popcount(x):
    return x.bit_count()


# ---------------------------------------------------------------------------
# Constructions
# ---------------------------------------------------------------------------

def _cyclic(K: int, B: int, v: int, seed: int):
    if v % B != 0:
        # Fallback: develop a seeded random balanced starter instead of pure cyclic.
        return _random(K, B, v, seed)
    s = v // B
    rng = random.Random(seed * 1_000_003 + K * 1_009 + B * 97 + 7)
    base, rem = divmod(K, s)
    # Spread the `rem` extra picks evenly over the s residue classes.
    extra_classes = {((q * s) // rem) for q in range(rem)} if rem else set()
    D = []
    for c in range(s):
        count = base + (1 if c in extra_classes else 0)
        if count <= 0:
            continue
        if count > B:
            raise ValueError(f"cyclic: count {count} > orbit B={B}")
        for p in rng.sample(range(B), count):
            D.append(p * s + c)
    if len(D) != K:
        raise AssertionError((len(D), K))
    blocks = []
    for j in range(B):
        blocks.append(tuple(sorted((e + j * s) % v for e in D)))
    return tuple(blocks)


def _random(K: int, B: int, v: int, seed: int):
    rng = random.Random(seed * 1_000_003 + K * 1_009 + B * 97 + 11)
    seen = set()
    blocks = []
    guard = 0
    while len(blocks) < B:
        blk = tuple(sorted(rng.sample(range(v), K)))
        guard += 1
        if guard > 10_000 * B:
            raise RuntimeError("random construction failed to find distinct blocks")
        if blk in seen:
            continue
        seen.add(blk)
        blocks.append(blk)
    return tuple(blocks)


def _greedy(K: int, B: int, v: int, seed: int, mode: str):
    rng = random.Random(seed * 1_000_003 + K * 1_009 + B * 97 + 13)
    order = list(range(v))
    rng.shuffle(order)
    prio = [0] * v
    for rank, e in enumerate(order):
        prio[e] = rank

    cov = [0] * v
    pair_cnt = [bytearray(v) for _ in range(v)]  # counts <= B <= 32 fits a byte
    triple_cnt = {} if mode == "triple" else None
    blocks = []

    for _j in range(B):
        chosen_mask = 0
        pair_overlap = [0] * v
        triple_overlap = [0] * v if mode == "triple" else None
        block = []
        for _slot in range(K):
            best_e = -1
            best_key = None
            for e in range(v):
                if (chosen_mask >> e) & 1:
                    continue
                if mode == "triple":
                    key = (cov[e], pair_overlap[e], triple_overlap[e], prio[e])
                else:
                    key = (cov[e], pair_overlap[e], prio[e])
                if best_key is None or key < best_key:
                    best_key = key
                    best_e = e
            e = best_e
            chosen_mask |= 1 << e
            block.append(e)

            row = pair_cnt[e]
            for e2 in range(v):
                if (chosen_mask >> e2) & 1:
                    continue
                pair_overlap[e2] += row[e2]

            if mode == "triple":
                for x in block[:-1]:
                    if e < x:
                        a, b = e, x
                    else:
                        a, b = x, e
                    for e2 in range(v):
                        if (chosen_mask >> e2) & 1:
                            continue
                        if e2 < a:
                            key3 = (e2 << 16) | (a << 8) | b
                        elif e2 < b:
                            key3 = (a << 16) | (e2 << 8) | b
                        else:
                            key3 = (a << 16) | (b << 8) | e2
                        c = triple_cnt.get(key3)
                        if c:
                            triple_overlap[e2] += c

        blk = tuple(sorted(block))
        blocks.append(blk)
        for e in blk:
            cov[e] += 1
        n = len(blk)
        for i in range(n):
            a = blk[i]
            ra = pair_cnt[a]
            for j in range(i + 1, n):
                b = blk[j]
                ra[b] += 1
                pair_cnt[b][a] += 1
        if mode == "triple":
            for a, b, c in itertools.combinations(blk, 3):
                key3 = (a << 16) | (b << 8) | c
                triple_cnt[key3] = triple_cnt.get(key3, 0) + 1
    return tuple(blocks)


@lru_cache(maxsize=None)
def _construct_cached(construction: str, K: int, B: int, v: int, seed: int):
    if K <= 0 or K > v:
        raise ValueError(f"invalid K={K} for v={v}")
    if B <= 0:
        raise ValueError(f"invalid B={B}")
    if construction == "cyclic":
        return _cyclic(K, B, v, seed)
    if construction == "random":
        return _random(K, B, v, seed)
    if construction == "greedy_pair":
        return _greedy(K, B, v, seed, mode="pair")
    if construction == "greedy_triple":
        return _greedy(K, B, v, seed, mode="triple")
    raise ValueError(f"unknown construction: {construction!r}")


def construct_blocks(construction: str, K: int, B: int, v: int = C.NUM_EXPERTS,
                     seed: int = 0):
    """Return B blocks (tuples of sorted expert ids) of size K over v experts."""
    return _construct_cached(construction, int(K), int(B), int(v), int(seed))


# ---------------------------------------------------------------------------
# Exact analyzer
# ---------------------------------------------------------------------------

def _analysis_core(blocks, K, B, v, construction, layers, expert_bytes):
    """Combinatorial + RAM metrics independent of layer-span m."""
    if len(blocks) != B:
        raise ValueError(f"expected {B} blocks, got {len(blocks)}")
    for blk in blocks:
        if len(blk) != K or len(set(blk)) != K:
            raise ValueError(f"block has wrong size or duplicates: len={len(blk)} K={K}")
        if min(blk) < 0 or max(blk) >= v:
            raise ValueError("expert id out of range")

    # multiplicity / per-(layer,expert) coverage
    cov = [0] * v
    for blk in blocks:
        for e in blk:
            cov[e] += 1
    covered_experts = sum(1 for c in cov if c > 0)
    uncovered_experts = v - covered_experts
    mean_mult = sum(cov) / v
    max_mult = max(cov)
    min_mult = min(cov)
    var_mult = sum((c - mean_mult) ** 2 for c in cov) / v
    std_mult = math.sqrt(var_mult)
    max_over_mean = (max_mult / mean_mult) if mean_mult > 0 else float("inf")

    # pairwise co-occurrence
    pair_cnt = [bytearray(v) for _ in range(v)]
    if B > 255:
        raise ValueError("pair counts assumed to fit in a byte (B <= 255)")
    for blk in blocks:
        n = len(blk)
        for i in range(n):
            a = blk[i]
            ra = pair_cnt[a]
            for j in range(i + 1, n):
                b = blk[j]
                ra[b] += 1
                pair_cnt[b][a] += 1

    total_pairs_all = math.comb(v, 2)
    total_pair_inc = B * math.comb(K, 2)
    covered_pairs = 0
    min_pc = 10 ** 9
    max_pc = 0
    for i in range(v):
        row = pair_cnt[i]
        for j in range(i + 1, v):
            c = row[j]
            if c:
                covered_pairs += 1
                if c < min_pc:
                    min_pc = c
                if c > max_pc:
                    max_pc = c
    if covered_pairs:
        min_pc_cov = min_pc
        mean_pc_cov = total_pair_inc / covered_pairs
        min_pc_all = min_pc if covered_pairs == total_pairs_all else 0
    else:
        min_pc_cov = 0
        mean_pc_cov = 0.0
        min_pc_all = 0
    pair_cov_fraction = covered_pairs / total_pairs_all
    mean_pc_all = total_pair_inc / total_pairs_all

    # triple co-occurrence (exact over covered triples; total universe C(v,3))
    triple_cnt = {}
    for blk in blocks:
        for a, b, c in itertools.combinations(blk, 3):
            key = (a << 16) | (b << 8) | c
            triple_cnt[key] = triple_cnt.get(key, 0) + 1
    total_triples_all = math.comb(v, 3)
    total_triple_inc = B * math.comb(K, 3)
    covered_triples = len(triple_cnt)
    if covered_triples:
        vals = triple_cnt.values()
        min_tc_cov = min(vals)
        max_tc_cov = max(vals)
        sum_tc = sum(vals)
        if sum_tc != total_triple_inc:
            raise AssertionError((sum_tc, total_triple_inc))
        mean_tc_cov = sum_tc / covered_triples
        min_tc_all = min_tc_cov if covered_triples == total_triples_all else 0
    else:
        min_tc_cov = 0
        max_tc_cov = 0
        mean_tc_cov = 0.0
        min_tc_all = 0
    triple_cov_fraction = covered_triples / total_triples_all
    mean_tc_all = total_triple_inc / total_triples_all
    del triple_cnt

    blocks_distinct = len({tuple(blk) for blk in blocks}) == B
    # Distinct blocks on every layer (the same family is permuted per layer) imply
    # distinct physical bundles: same group -> different block per layer, different
    # group -> disjoint layer spans.
    bundles_distinct = blocks_distinct

    expert_coverage_fraction = covered_experts / v
    layer_fully_covered = uncovered_experts == 0
    cells = layers * v
    cells_ge1 = covered_experts * layers
    replication_r = B * K / v
    total_copies = B * K * layers
    total_bytes = total_copies * expert_bytes
    base_copies = v * layers
    base_bytes = base_copies * expert_bytes

    return {
        "construction": construction,
        "K": K,
        "B": B,
        "v": v,
        "layers": layers,
        "replication_r": _round(replication_r),
        "coverage": {
            "expert_coverage_fraction": _round(expert_coverage_fraction),
            "covered_experts": covered_experts,
            "uncovered_experts_per_layer": uncovered_experts,
            "layer_fully_covered": bool(layer_fully_covered),
            "per_layer_expert_coverage": {
                "cells": cells,
                "cells_ge1": cells_ge1,
                "cells_ge1_fraction": _round(cells_ge1 / cells),
                "count_min": min_mult,
                "count_mean": _round(mean_mult),
                "count_max": max_mult,
            },
            "pair_coverage_fraction": _round(pair_cov_fraction),
            "triple_coverage_fraction": _round(triple_cov_fraction),
        },
        "multiplicity": {
            "min": min_mult,
            "mean": _round(mean_mult),
            "max": max_mult,
            "std": _round(std_mult),
        },
        "balance": {
            "max_over_mean": _round(max_over_mean),
            "multiplicity_std": _round(std_mult),
            "pair_max_over_mean_all": _round(
                (max_pc / mean_pc_all) if mean_pc_all > 0 else 0.0
            ),
            "pair_max_over_mean_covered": _round(
                (max_pc / mean_pc_cov) if mean_pc_cov > 0 else 0.0
            ),
        },
        "lambda2": {
            "total_incidences": total_pair_inc,
            "min_all": min_pc_all,
            "mean_all": _round(mean_pc_all),
            "max_all": max_pc,
            "min_covered": min_pc_cov,
            "mean_covered": _round(mean_pc_cov),
            "max_covered": max_pc,
            "covered_pairs": covered_pairs,
            "covered_fraction": _round(pair_cov_fraction),
            "universe_pairs": total_pairs_all,
        },
        "lambda3": {
            "total_incidences": total_triple_inc,
            "min_all": min_tc_all,
            "mean_all": _round(mean_tc_all),
            "max_all": max_tc_cov,
            "min_covered": min_tc_cov,
            "mean_covered": _round(mean_tc_cov),
            "max_covered": max_tc_cov,
            "covered_triples": covered_triples,
            "covered_fraction": _round(triple_cov_fraction),
            "universe_triples": total_triples_all,
        },
        "distinctness": {
            "blocks_distinct": bool(blocks_distinct),
            "bundles_distinct": bool(bundles_distinct),
            "distinct_blocks": len({tuple(blk) for blk in blocks}),
        },
        "ram": {
            "duplication_factor": _round(replication_r),
            "ram_duplication_factor": _round(replication_r),
            "total_resident_expert_copies": total_copies,
            "layer_resident_bytes": B * K * expert_bytes,
            "total_resident_bytes": total_bytes,
            "base_expert_copies": base_copies,
            "base_expert_bytes": base_bytes,
            "expert_bytes": expert_bytes,
            "expert_bytes_is_estimate": C.EXPERT_BYTES_IS_ESTIMATE,
        },
    }


@lru_cache(maxsize=None)
def _analysis_cached(blocks_tuple, K, B, v, construction, layers, expert_bytes):
    return _analysis_core(blocks_tuple, K, B, v, construction, layers, expert_bytes)


def analyze_blocks(blocks, K, B, m, construction, v=C.NUM_EXPERTS,
                   layers=C.NUM_LAYERS, expert_bytes=C.DEFAULT_EXPERT_BYTES):
    """Exact analyzer for one design (blocks) including m-layer packaging."""
    blocks_tuple = tuple(tuple(sorted(int(e) for e in blk)) for blk in blocks)
    core = copy.deepcopy(
        _analysis_cached(blocks_tuple, int(K), int(B), int(v), str(construction),
                         int(layers), int(expert_bytes))
    )
    groups = (layers + m - 1) // m
    base_size = layers // m
    rem = layers % m
    group_sizes = [m] * base_size + ([rem] if rem else [])
    physical_bundles = B * groups
    max_layers = max(group_sizes)
    min_layers = min(group_sizes)
    experts_per_bundle_avg = K * layers / groups
    result = core
    result["m"] = int(m)
    result["packaging"] = {
        "layer_span_m": int(m),
        "layer_groups": groups,
        "group_sizes": group_sizes,
        "physical_bundles": physical_bundles,
        "min_layers_per_bundle": min_layers,
        "max_layers_per_bundle": max_layers,
        "experts_per_bundle_avg": _round(experts_per_bundle_avg),
        "expert_copies_per_bundle_min": K * min_layers,
        "expert_copies_per_bundle_max": K * max_layers,
        "bytes_per_bundle_avg": _round(experts_per_bundle_avg * expert_bytes),
        "bundle_granularity_bytes": K * m * expert_bytes,
        "total_resident_bytes_check": physical_bundles * experts_per_bundle_avg * expert_bytes,
    }
    return result


# ---------------------------------------------------------------------------
# Sweep, Pareto frontier, shortlist
# ---------------------------------------------------------------------------

def sweep_designs(ks=C.SWEEP_K, bs=C.SWEEP_B, ms=C.SWEEP_M,
                  constructions=CONSTRUCTIONS, seed: int = 0,
                  expert_bytes: int = C.DEFAULT_EXPERT_BYTES):
    """Full parameter sweep; one entry per (K, B, construction, m)."""
    entries = []
    for K in ks:
        for B in bs:
            for construction in constructions:
                blocks = construct_blocks(construction, K, B, seed=seed)
                for m in ms:
                    entries.append(
                        analyze_blocks(blocks, K, B, m, construction,
                                       expert_bytes=expert_bytes)
                    )
    return entries


def _design_key(entry):
    return (entry["construction"], entry["K"], entry["B"], entry["v"])


def _prefer_m(entries):
    """Collapse m variants (identical combinatorial metrics) to one representative."""
    best = {}
    for e in entries:
        k = _design_key(e)
        if k not in best:
            best[k] = e
        else:
            # prefer m=8 if available, else the smallest m
            cur = best[k]
            if e["m"] == 8 and cur["m"] != 8:
                best[k] = e
            elif e["m"] != 8 and cur["m"] != 8 and e["m"] < cur["m"]:
                best[k] = e
    return list(best.values())


def _quality(entry):
    cov = entry["coverage"]
    bal = entry["balance"]
    return (
        1 if bal["max_over_mean"] <= 1.0000001 else 0,
        cov["pair_coverage_fraction"],
        cov["triple_coverage_fraction"],
        -entry["lambda2"]["max_all"],
        -entry["ram"]["duplication_factor"],
    )


def pareto_frontier(entries, require_full_coverage: bool = True):
    """RAM-vs-coverage Pareto frontier (one representative per RAM factor).

    Objectives: minimise duplication factor; maximise expert / pair / triple
    coverage; minimise multiplicity imbalance.  Partial-coverage designs are
    excluded by default because uncovered experts fall back to flat reads.
    """
    pool = [e for e in entries if (e["coverage"]["layer_fully_covered"]
                                   or not require_full_coverage)]
    reps = _prefer_m(pool)
    by_factor = {}
    for e in reps:
        f = round(e["ram"]["duplication_factor"], 9)
        cur = by_factor.get(f)
        if cur is None or _quality(e) > _quality(cur):
            by_factor[f] = e
    candidates = [by_factor[f] for f in sorted(by_factor)]

    def metrics(e):
        return (
            e["ram"]["duplication_factor"],
            e["coverage"]["expert_coverage_fraction"],
            e["coverage"]["pair_coverage_fraction"],
            e["coverage"]["triple_coverage_fraction"],
            -e["balance"]["max_over_mean"],
        )

    frontier = []
    for e in candidates:
        em = metrics(e)
        dominated = False
        for o in candidates:
            if o is e:
                continue
            om = metrics(o)
            # o dominates e: <= ram, >= coverage/balance, and strictly better somewhere
            if (om[0] <= em[0] and om[1] >= em[1] and om[2] >= em[2]
                    and om[3] >= em[3] and om[4] >= em[4]
                    and om != em):
                dominated = True
                break
        if not dominated:
            frontier.append(e)
    frontier.sort(key=lambda e: e["ram"]["duplication_factor"])
    return frontier


def shortlist_designs(entries, max_n: int = 6):
    """3-6 shortlisted full-coverage designs spanning the RAM spectrum."""
    full = [e for e in entries if e["coverage"]["layer_fully_covered"]
            and e["distinctness"]["bundles_distinct"]]
    reps = _prefer_m(full)
    by_r = {}
    for e in reps:
        r = round(e["ram"]["duplication_factor"])
        if abs(e["ram"]["duplication_factor"] - r) > 1e-9:
            continue
        cur = by_r.get(r)
        if cur is None or _quality(e) > _quality(cur):
            by_r[r] = e
    selected = [by_r[r] for r in sorted(by_r)]
    chosen = {_design_key(e) for e in selected}
    # Add diverse runner-ups so block sizes K are represented as well.
    remaining = [e for e in reps if _design_key(e) not in chosen]
    remaining.sort(key=_quality, reverse=True)
    for k_need in sorted({e["K"] for e in reps} - {x["K"] for x in selected}):
        if len(selected) >= max_n:
            break
        cands = [e for e in remaining if e["K"] == k_need
                 and _design_key(e) not in chosen]
        if cands:
            cands.sort(key=_quality, reverse=True)
            selected.append(cands[0])
            chosen.add(_design_key(cands[0]))
    # Fill any remaining slots with construction diversity.
    for e in remaining:
        if len(selected) >= max_n:
            break
        if _design_key(e) in chosen:
            continue
        if any(x["construction"] == e["construction"] for x in selected):
            continue
        selected.append(e)
        chosen.add(_design_key(e))
    for e in remaining:
        if len(selected) >= max_n:
            break
        if _design_key(e) not in chosen:
            selected.append(e)
            chosen.add(_design_key(e))
    selected.sort(key=lambda e: (e["ram"]["duplication_factor"], e["K"], e["B"]))
    return selected[:max_n]


def pareto_table_rows(entries):
    """Rows for the RAM-vs-coverage Pareto table (best construction per K,B at m=8)."""
    reps = _prefer_m(entries)
    rows = []
    keys = sorted({(e["K"], e["B"]) for e in reps}, key=lambda kb: (kb[0] * kb[1], kb[0]))
    for K, B in keys:
        cands = [e for e in reps if e["K"] == K and e["B"] == B]
        cands.sort(key=_quality, reverse=True)
        best = cands[0]
        # m variants for packaging summary
        ms = sorted({e["m"] for e in entries if e["K"] == K and e["B"] == B
                     and e["construction"] == best["construction"]})
        rows.append({
            "K": K, "B": B,
            "construction": best["construction"],
            "r": best["ram"]["duplication_factor"],
            "expert_cov": best["coverage"]["expert_coverage_fraction"],
            "pair_cov": best["coverage"]["pair_coverage_fraction"],
            "triple_cov": best["coverage"]["triple_coverage_fraction"],
            "mult_min": best["multiplicity"]["min"],
            "mult_max": best["multiplicity"]["max"],
            "bal": best["balance"]["max_over_mean"],
            "l2_max": best["lambda2"]["max_all"],
            "l2_mean_cov": best["lambda2"]["mean_covered"],
            "l3_max": best["lambda3"]["max_all"],
            "ram_bytes": best["ram"]["total_resident_bytes"],
            "physical_bundles_m8": best["packaging"]["physical_bundles"],
            "full_coverage": best["coverage"]["layer_fully_covered"],
            "m_variants": ms,
        })
    return rows
