#!/usr/bin/env python3
"""Tests for microbench/analyze.py (cost-model calibration from results CSV)."""

import csv
import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import analyze  # noqa: E402

W_QUANT = 1204224.0
W_DENSE = 12582912.0
FLOPS_ROW = 6291456.0

HEADER = [
    "approach", "kind", "mode", "threads", "layers", "experts_per_layer", "rows",
    "bundles", "bundle_k", "bundle_m", "iters", "rounds_per_layer",
    "time_ms_per_expert", "time_ms_per_layer", "experts_per_sec", "rows_per_sec",
    "bytes_per_expert_weights", "bytes_per_expert_quant_est",
    "bytes_touched_weights_per_iter", "bytes_touched_quant_est_per_iter",
    "effective_gbps", "effective_gflops", "checksum",
]


def make_row(**kw):
    row = {k: "" for k in HEADER}
    for k, v in kw.items():
        row[k] = str(v)
    return row


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestAnalyze(unittest.TestCase):
    def _synthetic_ggml_rows(self, bw=10.0, gflops=40.0, tfix=0.05):
        """T_expert(r) = tfix + w/(bw*1e6) + r*flops/(gflops*1e6)."""
        rows = []
        rows.append(make_row(
            approach="ggml", kind="bandwidth", mode="read-sum", threads=4,
            iters=3, time_ms_per_layer=32.0,
            bytes_touched_weights_per_iter=256 * 1024 * 1024,
            effective_gbps=12.5,
        ))
        rows.append(make_row(
            approach="ggml", kind="overhead", mode="tiny-gemm", threads=4,
            experts_per_layer=8, iters=50, time_ms_per_expert=tfix,
            time_ms_per_layer=tfix * 8 * 50,
        ))
        for r in [1, 2, 4, 8, 16, 32]:
            t = tfix + W_QUANT / (bw * 1e6) + r * FLOPS_ROW / (gflops * 1e6)
            rows.append(make_row(
                approach="ggml", kind="bench", mode="scattered", threads=4,
                layers=4, experts_per_layer=8, rows=r, bundles=32, bundle_k=16,
                bundle_m=4, iters=10, rounds_per_layer=0.0,
                time_ms_per_expert=t, time_ms_per_layer=t * 32,
                experts_per_sec=(4 * 8) / (t * 32 / 1000.0),
                rows_per_sec=(4 * 8 * r) / (t * 32 / 1000.0),
                bytes_per_expert_weights=W_QUANT,
                bytes_per_expert_quant_est=W_QUANT,
                bytes_touched_weights_per_iter=4 * 8 * W_QUANT,
                bytes_touched_quant_est_per_iter=4 * 8 * W_QUANT,
                effective_gbps=W_QUANT / (t * 1e6),
                effective_gflops=(r * FLOPS_ROW) / (t * 1e6),
                checksum=1.0,
            ))
        return rows

    def test_fit_recovers_measured_params(self):
        rows = self._synthetic_ggml_rows(bw=10.0, gflops=40.0, tfix=0.05)
        report = analyze.analyze_rows(rows)
        self.assertEqual(len(report["groups"]), 1)
        g = report["groups"][0]
        self.assertEqual(g["approach"], "ggml")
        self.assertEqual(g["mode"], "scattered")
        self.assertEqual(g["threads"], 4)
        self.assertAlmostEqual(g["intercept_ms"], 0.05 + W_QUANT / (10.0 * 1e6), places=7)
        self.assertAlmostEqual(g["slope_ms_per_row"], FLOPS_ROW / (40.0 * 1e6), places=9)
        self.assertAlmostEqual(g["r2"], 1.0, places=6)
        self.assertAlmostEqual(g["t_fixed_ms"], 0.05, places=7)
        self.assertEqual(g["t_fixed_source"], "overhead_probe")
        self.assertAlmostEqual(g["bw_eff_gbps"], 10.0, places=4)
        self.assertAlmostEqual(g["gflops_eff"], 40.0, places=4)
        self.assertAlmostEqual(g["seq_bw_gbps"], 12.5, places=4)
        self.assertAlmostEqual(g["w_model_bytes"], W_QUANT, places=0)
        self.assertEqual(g["model_bytes_source"], "iq3_xxs_measured")
        # crossover rows at r where compute == mem+fixed
        expected_cross = (0.05 + W_QUANT / (10.0 * 1e6)) / (FLOPS_ROW / (40.0 * 1e6))
        self.assertAlmostEqual(g["crossover_rows"], expected_cross, places=3)
        # predictions reproduce measured times
        preds = {p["rows"]: p for p in g["predictions"]}
        self.assertEqual(set(preds.keys()), {1, 2, 4, 8, 16, 32})
        for r in [1, 2, 4, 8, 16, 32]:
            t_meas = 0.05 + W_QUANT / (10.0 * 1e6) + r * FLOPS_ROW / (40.0 * 1e6)
            self.assertAlmostEqual(preds[r]["predicted_ms_per_expert"], t_meas, places=7)
            self.assertAlmostEqual(preds[r]["measured_ms_per_expert"], t_meas, places=7)

    def test_proxy_scales_model_bytes_to_quant_estimate(self):
        rows = []
        bw = 8.0
        gflops = 30.0
        tfix = 0.03
        rows.append(make_row(
            approach="proxy", kind="bandwidth", mode="read-sum", threads=2,
            effective_gbps=9.0,
        ))
        rows.append(make_row(
            approach="proxy", kind="overhead", mode="tiny-gemm", threads=2,
            time_ms_per_expert=tfix,
        ))
        for r in [1, 4, 16]:
            t = tfix + W_DENSE / (bw * 1e6) + r * FLOPS_ROW / (gflops * 1e6)
            rows.append(make_row(
                approach="proxy", kind="bench", mode="bundle", threads=2,
                layers=4, experts_per_layer=8, rows=r, bundles=32, bundle_k=16,
                bundle_m=4, iters=5, rounds_per_layer=2.5,
                time_ms_per_expert=t, bytes_per_expert_weights=W_DENSE,
                bytes_per_expert_quant_est=W_QUANT,
                bytes_touched_weights_per_iter=4 * 8 * W_DENSE,
                bytes_touched_quant_est_per_iter=4 * 8 * W_QUANT,
                effective_gbps=W_DENSE / (t * 1e6),
                effective_gflops=(r * FLOPS_ROW) / (t * 1e6),
                checksum=2.0,
            ))
        report = analyze.analyze_rows(rows)
        self.assertEqual(len(report["groups"]), 1)
        g = report["groups"][0]
        self.assertEqual(g["approach"], "proxy")
        self.assertAlmostEqual(g["bw_eff_gbps"], bw, places=4)
        self.assertAlmostEqual(g["gflops_eff"], gflops, places=4)
        self.assertEqual(g["model_bytes_source"], "iq3_xxs_estimate_from_dense_proxy")
        self.assertAlmostEqual(g["w_model_bytes"], W_QUANT, places=0)
        # predicted memory term must use quant bytes, not dense bytes
        preds = {p["rows"]: p for p in g["predictions"]}
        self.assertAlmostEqual(preds[1]["mem_term_ms"], W_QUANT / (bw * 1e6), places=7)
        self.assertAlmostEqual(preds[1]["fixed_term_ms"], tfix, places=7)
        self.assertAlmostEqual(preds[4]["compute_term_ms"],
                               4 * FLOPS_ROW / (gflops * 1e6), places=7)
        self.assertAlmostEqual(preds[4]["predicted_ms_per_expert"],
                               tfix + W_QUANT / (bw * 1e6)
                               + 4 * FLOPS_ROW / (gflops * 1e6), places=7)
        # measured dense time is much larger; model makes the quantization delta explicit
        self.assertGreater(preds[4]["measured_ms_per_expert"],
                           preds[4]["predicted_ms_per_expert"])

    def test_missing_probes_falls_back_gracefully(self):
        rows = []
        bw = 5.0
        gflops = 20.0
        for r in [1, 2, 4]:
            t = 0.02 + W_QUANT / (bw * 1e6) + r * FLOPS_ROW / (gflops * 1e6)
            rows.append(make_row(
                approach="ggml", kind="bench", mode="bundle-hot", threads=1,
                layers=4, experts_per_layer=8, rows=r, bundles=32, bundle_k=16,
                bundle_m=4, iters=3, rounds_per_layer=1.0,
                time_ms_per_expert=t, bytes_per_expert_weights=W_QUANT,
                bytes_per_expert_quant_est=W_QUANT,
                bytes_touched_weights_per_iter=4 * 8 * W_QUANT,
                bytes_touched_quant_est_per_iter=4 * 8 * W_QUANT,
                effective_gbps=W_QUANT / (t * 1e6),
                effective_gflops=r * FLOPS_ROW / (t * 1e6),
                checksum=3.0,
            ))
        report = analyze.analyze_rows(rows)
        g = report["groups"][0]
        self.assertEqual(g["t_fixed_source"], "none")
        self.assertAlmostEqual(g["t_fixed_ms"], 0.0, places=9)
        # with t_fixed=0 and no probe, BW_eff absorbs the whole intercept
        self.assertIsNotNone(g["bw_eff_gbps"])
        self.assertGreater(g["bw_eff_gbps"], 0.0)
        self.assertAlmostEqual(g["bw_eff_gbps"],
                               W_QUANT / ((0.02 + W_QUANT / (bw * 1e6)) * 1e6), places=4)

    def test_markdown_and_json_render(self):
        rows = self._synthetic_ggml_rows()
        report = analyze.analyze_rows(rows)
        md = analyze.render_markdown(report)
        self.assertIn("Calibration summary", md)
        self.assertIn("Predicted cost model", md)
        self.assertIn("ggml", md)
        self.assertIn("scattered", md)
        rounded = analyze.round_floats(report)
        import json
        s = json.dumps(rounded)
        self.assertIn("groups", s)

    def test_cli_end_to_end(self):
        rows = self._synthetic_ggml_rows()
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "results.csv")
            out_md = os.path.join(td, "cost_model.md")
            out_json = os.path.join(td, "cost_model.json")
            write_csv(inp, rows)
            rc = analyze.main([inp, "--md", out_md, "--json", out_json])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out_md))
            self.assertTrue(os.path.exists(out_json))
            with open(out_md) as f:
                txt = f.read()
            self.assertIn("scattered", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
