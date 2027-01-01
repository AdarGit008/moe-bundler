#!/usr/bin/env python3
"""
analyze.py — calibrate the Phase-0 expert-GEMM cost model from microbenchmark CSV.

Reads one or more results CSV files produced by mb_ggml / mb_proxy and fits,
per (approach, mode, threads, layout params) group:

    T_expert(rows) = t_fixed + w / (BW_eff * 1e6) + rows * FLOPs_row / (GFLOPs_eff * 1e6)

  * t_fixed  : per-expert fixed overhead from the 'overhead' probe row
               (or, if absent, inferred from the streaming bandwidth probe;
               or 0 if neither is present — recorded in t_fixed_source).
  * BW_eff   : effective expert-weight bandwidth calibrated from the measured
               intercept (intercept - t_fixed = w / (BW_eff * 1e6)).
  * GFLOPs_eff: effective per-row GEMM rate calibrated from the measured slope.

For faithful 'ggml' runs, w is the measured IQ3_XXS expert byte size (3.0625 bpw).
For 'proxy' runs (dense f32 weights), BW_eff and GFLOPs_eff are calibrated on the
dense proxy, and the model's memory term is scaled to the IQ3_XXS byte estimate;
those predictions are explicitly labeled estimates, not measurements.

Standard library only (python3 >= 3.8).
"""

import argparse
import csv
import json
import math
import statistics
import sys

FLOPS_PER_ROW_PER_EXPERT = 6291456.0  # 2 * (1024*2048 + 2048*512)
IQ3_XXS_EXPERT_BYTES = 1204224.0      # 3,145,728 params * 3.0625 bits / 8
DENSE_EXPERT_BYTES = 12582912.0       # 3,145,728 params * 4 bytes

NUMERIC_KEYS = ("rows", "time_ms_per_expert", "bytes_per_expert_weights",
                "bytes_per_expert_quant_est", "effective_gbps", "checksum")


def _as_float(row, key, default=None):
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _as_int(row, key, default=0):
    v = row.get(key)
    if v is None or v == "":
        return default
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path, "r", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
    return rows


def _linear_fit(xs, ys):
    """Ordinary least squares; returns (intercept, slope, r2) or (None, None, None)."""
    n = len(xs)
    if n < 2:
        return None, None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0:
        return None, None, None
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0.0 else 1.0
    return intercept, slope, r2


def _finite(x):
    return x if (x is not None and math.isfinite(x)) else None


def _median(values):
    if not values:
        return None
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    return float(statistics.median(values))


def analyze_rows(rows):
    bench = []
    bandwidth = {}  # (approach, threads) -> list[gbps]
    overhead = {}   # (approach, threads) -> list[ms]
    for r in rows:
        kind = (r.get("kind") or "").strip()
        approach = (r.get("approach") or "").strip()
        threads = _as_int(r, "threads")
        if kind == "bench":
            bench.append(r)
        elif kind == "bandwidth":
            g = _as_float(r, "effective_gbps")
            if g is not None:
                bandwidth.setdefault((approach, threads), []).append(g)
        elif kind == "overhead":
            t = _as_float(r, "time_ms_per_expert")
            if t is not None:
                overhead.setdefault((approach, threads), []).append(t)

    groups_map = {}
    for r in bench:
        key = (
            (r.get("approach") or "").strip(),
            (r.get("mode") or "").strip(),
            _as_int(r, "threads"),
            _as_int(r, "layers"),
            _as_int(r, "experts_per_layer"),
            _as_int(r, "bundles"),
            _as_int(r, "bundle_k"),
            _as_int(r, "bundle_m"),
        )
        groups_map.setdefault(key, []).append(r)

    groups = []
    for key in sorted(groups_map.keys()):
        approach, mode, threads, layers, experts, bundles, bk, bm = key
        pts = groups_map[key]
        # keep one measured point per row count (average if duplicated)
        by_rows = {}
        for r in pts:
            rr = _as_int(r, "rows")
            t = _as_float(r, "time_ms_per_expert")
            if t is None:
                continue
            by_rows.setdefault(rr, []).append(t)
        row_values = sorted(by_rows.keys())
        xs = [float(rr) for rr in row_values]
        ys = [sum(by_rows[rr]) / len(by_rows[rr]) for rr in row_values]

        intercept, slope, r2 = _linear_fit(xs, ys)

        w_actual = _as_float(pts[0], "bytes_per_expert_weights")
        w_quant_est = _as_float(pts[0], "bytes_per_expert_quant_est", IQ3_XXS_EXPERT_BYTES)
        if w_quant_est is None or w_quant_est <= 0:
            w_quant_est = IQ3_XXS_EXPERT_BYTES
        if approach == "ggml" and w_actual is not None and w_actual > 0:
            w_model = w_actual
            model_bytes_source = "iq3_xxs_measured"
        else:
            w_model = w_quant_est
            model_bytes_source = "iq3_xxs_estimate_from_dense_proxy"

        seq_bw = None
        bw_vals = bandwidth.get((approach, threads))
        if bw_vals:
            seq_bw = max(bw_vals)

        t_fixed = _median(overhead.get((approach, threads)))
        if t_fixed is not None:
            t_fixed_source = "overhead_probe"
        elif seq_bw is not None and seq_bw > 0 and w_actual is not None and intercept is not None:
            inferred = intercept - w_actual / (seq_bw * 1e6)
            t_fixed = max(0.0, inferred)
            t_fixed_source = "bandwidth_probe"
        else:
            t_fixed = 0.0
            t_fixed_source = "none"

        bw_eff = None
        if intercept is not None and w_actual is not None and w_actual > 0:
            denom = intercept - t_fixed
            if denom > 0:
                bw_eff = w_actual / (denom * 1e6)

        gflops_eff = None
        if slope is not None and slope > 0:
            gflops_eff = FLOPS_PER_ROW_PER_EXPERT / (slope * 1e6)

        crossover = None
        if bw_eff is not None and gflops_eff is not None and bw_eff > 0 and gflops_eff > 0:
            base = w_model / (bw_eff * 1e6) + t_fixed
            per_row = FLOPS_PER_ROW_PER_EXPERT / (gflops_eff * 1e6)
            if per_row > 0:
                crossover = base / per_row

        predictions = []
        for rr, measured in zip(row_values, ys):
            mem_term = None
            compute_term = None
            predicted = None
            if bw_eff is not None and bw_eff > 0:
                mem_term = w_model / (bw_eff * 1e6)
            if gflops_eff is not None and gflops_eff > 0:
                compute_term = rr * FLOPS_PER_ROW_PER_EXPERT / (gflops_eff * 1e6)
            if mem_term is not None and compute_term is not None:
                predicted = mem_term + t_fixed + compute_term
            ratio = None
            if predicted is not None and predicted > 0:
                ratio = measured / predicted
            predictions.append({
                "rows": rr,
                "measured_ms_per_expert": measured,
                "mem_term_ms": mem_term,
                "fixed_term_ms": t_fixed,
                "compute_term_ms": compute_term,
                "predicted_ms_per_expert": predicted,
                "measured_over_predicted": ratio,
            })

        rounds_vals = [_as_float(r, "rounds_per_layer") for r in pts]
        rounds_mean = _median(rounds_vals)

        groups.append({
            "approach": approach,
            "mode": mode,
            "threads": threads,
            "layers": layers,
            "experts_per_layer": experts,
            "bundles": bundles,
            "bundle_k": bk,
            "bundle_m": bm,
            "n_points": len(row_values),
            "rows": row_values,
            "rounds_per_layer": rounds_mean,
            "intercept_ms": intercept,
            "slope_ms_per_row": slope,
            "r2": r2,
            "t_fixed_ms": t_fixed,
            "t_fixed_source": t_fixed_source,
            "bw_eff_gbps": bw_eff,
            "seq_bw_gbps": seq_bw,
            "bw_eff_over_seq": (bw_eff / seq_bw) if (bw_eff and seq_bw and seq_bw > 0) else None,
            "gflops_eff": gflops_eff,
            "w_actual_bytes": w_actual,
            "w_model_bytes": w_model,
            "model_bytes_source": model_bytes_source,
            "flops_per_row": FLOPS_PER_ROW_PER_EXPERT,
            "crossover_rows": crossover,
            "predictions": predictions,
        })

    notes = []
    if any(g["approach"] != "ggml" for g in groups):
        notes.append(
            "Proxy rows use dense f32 weights; BW_eff/GFLOPs_eff are layout-only proxy "
            "calibrations and model predictions scale the memory term to IQ3_XXS bytes "
            "(estimate, not a measurement).")
    if any(g["t_fixed_source"] == "none" for g in groups):
        notes.append(
            "Some groups had no overhead/bandwidth probe row; t_fixed was fixed to 0 and "
            "BW_eff absorbs the whole intercept.")
    if any(g["t_fixed_source"] == "bandwidth_probe" for g in groups):
        notes.append(
            "t_fixed for some groups was inferred from intercept minus measured-bytes/"
            "streaming-bandwidth (no overhead probe row found).")

    return {"groups": groups, "notes": notes}


def _fmt(x, digits=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "NA"
    if isinstance(x, float):
        return f"{x:.{digits}g}"
    return str(x)


def render_markdown(report):
    lines = []
    lines.append("# Phase-0 microbenchmark cost model (generated)")
    lines.append("")
    lines.append("Generated by `microbench/analyze.py` from the results CSV. "
                 "Formula: `T_expert(rows) = w/(BW_eff*1e6) + t_fixed + "
                 "rows*FLOPs_row/(GFLOPs_eff*1e6)` with "
                 f"`FLOPs_row = {int(FLOPS_PER_ROW_PER_EXPERT)}` per expert.")
    lines.append("")
    lines.append("## Calibration summary")
    lines.append("")
    lines.append("| approach | mode | threads | rows | rounds/layer | intercept ms | slope ms/row | r2 | "
                 "t_fixed ms | t_fixed src | BW_eff GB/s | seq BW GB/s | GFLOP/s | crossover rows | "
                 "w_model B | bytes source |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|")
    for g in report["groups"]:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                g["approach"], g["mode"], g["threads"], g["n_points"],
                _fmt(g["rounds_per_layer"]),
                _fmt(g["intercept_ms"], 6), _fmt(g["slope_ms_per_row"], 6),
                _fmt(g["r2"], 4), _fmt(g["t_fixed_ms"], 6), g["t_fixed_source"],
                _fmt(g["bw_eff_gbps"], 5), _fmt(g["seq_bw_gbps"], 5),
                _fmt(g["gflops_eff"], 5), _fmt(g["crossover_rows"], 5),
                _fmt(g["w_model_bytes"], 8), g["model_bytes_source"]))
    lines.append("")
    lines.append("## Predicted cost model")
    lines.append("")
    lines.append("Per-expert term breakdown (ms). `predicted` is the calibrated model in the "
                 "model-bytes column above; `meas/pred` is measured / predicted.")
    lines.append("")
    for g in report["groups"]:
        lines.append(f"### {g['approach']} / {g['mode']} / threads={g['threads']} "
                     f"(layers={g['layers']}, experts={g['experts_per_layer']}, "
                     f"B={g['bundles']}, K={g['bundle_k']}, m={g['bundle_m']})")
        lines.append("")
        lines.append("| rows | measured ms/expert | mem term ms | fixed term ms | "
                     "compute term ms | predicted ms/expert | meas/pred |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for p in g["predictions"]:
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    p["rows"], _fmt(p["measured_ms_per_expert"], 6),
                    _fmt(p["mem_term_ms"], 6), _fmt(p["fixed_term_ms"], 6),
                    _fmt(p["compute_term_ms"], 6),
                    _fmt(p["predicted_ms_per_expert"], 6),
                    _fmt(p["measured_over_predicted"], 4)))
        lines.append("")
    if report.get("notes"):
        lines.append("## Notes")
        lines.append("")
        for n in report["notes"]:
            lines.append(f"- {n}")
        lines.append("")
    return "\n".join(lines)


def round_floats(obj, ndigits=6):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v, ndigits) for v in obj]
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description="Calibrate the Phase-0 microbenchmark cost model.")
    ap.add_argument("csv", nargs="+", help="results CSV file(s) from mb_ggml / mb_proxy")
    ap.add_argument("--md", default=None, help="write markdown report to this path")
    ap.add_argument("--json", default=None, help="write JSON model to this path")
    args = ap.parse_args(argv)

    rows = read_rows(args.csv)
    report = analyze_rows(rows)
    if not report["groups"]:
        print("analyze.py: no bench rows found in input", file=sys.stderr)
        return 1
    md = render_markdown(report)
    if args.md:
        with open(args.md, "w") as f:
            f.write(md + "\n")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(round_floats(report), f, indent=2, sort_keys=True)
            f.write("\n")
    if not args.md and not args.json:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
