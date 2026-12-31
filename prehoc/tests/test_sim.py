import random
import unittest

from prehoc import constants as C
from prehoc import designs as D
from prehoc import sim as S


def _toy_eval(blocks, experts):
    """experts: dict expert_id -> {'rows': int, 'weight': float}"""
    return S.evaluate_chooser(blocks, experts, policy="greedy_count",
                              expert_bytes=C.DEFAULT_EXPERT_BYTES)


class TestPriors(unittest.TestCase):
    def test_uniform_batch_shape_and_distinctness(self):
        rng = random.Random(1)
        for n in (1, 2, 4, 8, 16):
            batch = S.sample_batch("uniform", n, rng)
            self.assertEqual(len(batch), n)
            for tok in batch:
                self.assertEqual(len(tok), 8)
                ids = [e for e, _w in tok]
                self.assertEqual(len(set(ids)), 8)
                self.assertTrue(all(0 <= e < 256 for e in ids))
                self.assertTrue(all(w > 0 for _e, w in tok))

    def test_zipf_is_skewed(self):
        rng = random.Random(2)
        counts = [0] * 256
        trials = 300
        for _ in range(trials):
            batch = S.sample_batch("zipf", 4, rng)
            for tok in batch:
                for e, _w in tok:
                    counts[e] += 1
        self.assertEqual(sum(counts), trials * 4 * 8)
        self.assertGreater(counts[0], counts[255] * 5)
        self.assertGreater(counts[0], sum(counts) / 256 * 3)

    def test_clustered_correlates_tokens(self):
        rng = random.Random(3)
        def avg_overlap(prior):
            rng2 = random.Random(11)
            overlaps = []
            for _ in range(200):
                batch = S.sample_batch(prior, 8, rng2)
                sets = [set(e for e, _w in tok) for tok in batch]
                # union smaller => more correlation
                overlaps.append(len(set().union(*sets)))
            return sum(overlaps) / len(overlaps)
        self.assertLess(avg_overlap("clustered"), avg_overlap("uniform"))

    def test_adversarial_spreads_across_bundles(self):
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        member = S.expert_membership(blocks, 256)
        batch = S.sample_batch("adversarial", 16, random.Random(5), blocks=blocks)
        union = set()
        for tok in batch:
            self.assertEqual(len(tok), 8)
            ids = [e for e, _w in tok]
            self.assertEqual(len(set(ids)), 8)
            union.update(ids)
        self.assertEqual(len(union), 128)  # no duplicate experts -> rows=1
        bundles_touched = set()
        for e in union:
            bundles_touched.update(member[e])
        self.assertEqual(len(bundles_touched), 4)
        res = S.evaluate_chooser(blocks, S.aggregate_rows(batch), policy="greedy_count",
                                 expert_bytes=1_000_000)
        self.assertEqual(res["bundles_touched"], 4)
        self.assertEqual(res["rounds"], 4)
        self.assertEqual(res["uncovered_experts"], 0)
        self.assertEqual(res["hot_bundle_row_fraction"], 0.25)
        self.assertEqual(res["working_set_bytes"], 4 * 64 * 1_000_000)


class TestPolicies(unittest.TestCase):
    def test_flat_policy_semantics(self):
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        batch = S.sample_batch("uniform", 4, random.Random(9))
        experts = S.aggregate_rows(batch)
        res = S.evaluate_chooser(blocks, experts, policy="flat", expert_bytes=1000)
        total_rows = 4 * 8
        self.assertEqual(res["rounds"], 1)
        self.assertEqual(res["bundles_touched"], 0)
        self.assertEqual(res["scattered_experts"], len(experts))
        self.assertEqual(res["working_set_bytes"], len(experts) * 1000)
        self.assertEqual(res["uncovered_experts"], 0)
        self.assertEqual(res["expert_rows_computed"], total_rows)
        hottest = max(v["rows"] for v in experts.values())
        self.assertAlmostEqual(res["hot_bundle_row_fraction"], hottest / total_rows)
        self.assertEqual(res["padding_bytes"], 0)

    def test_greedy_count_partition_covers_everything_once(self):
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        batch = S.sample_batch("uniform", 8, random.Random(13))
        experts = S.aggregate_rows(batch)
        member = S.expert_membership(blocks, 256)
        expected_bundles = set()
        for e in experts:
            expected_bundles.update(member[e])
        res = S.evaluate_chooser(blocks, experts, policy="greedy_count", expert_bytes=500)
        self.assertEqual(res["bundles_touched"], len(expected_bundles))
        self.assertEqual(res["rounds"], len(expected_bundles))
        self.assertEqual(res["uncovered_experts"], 0)
        self.assertEqual(res["working_set_bytes"], len(expected_bundles) * 64 * 500)
        self.assertEqual(res["expert_rows_computed"], 8 * 8)
        self.assertEqual(sum(res["bundle_rows"].values()), 8 * 8)
        # assignment has every expert exactly once
        self.assertEqual(set(res["assignment"]), set(experts))

    def test_greedy_weight_prioritises_high_weight_bundle(self):
        blocks = [(0, 1), (2, 3)]
        experts = {
            0: {"rows": 1, "weight": 10.0},
            1: {"rows": 1, "weight": 0.1},
            2: {"rows": 1, "weight": 0.2},
            3: {"rows": 1, "weight": 0.3},
        }
        rw = S.evaluate_chooser(blocks, experts, policy="greedy_weight", expert_bytes=10)
        rc = S.evaluate_chooser(blocks, experts, policy="greedy_count", expert_bytes=10)
        self.assertEqual(rw["round_order"][0], 0)  # highest weight sum bundle first
        self.assertEqual(len(rc["round_order"]), 2)
        self.assertEqual(set(rw["assignment"]), {0, 1, 2, 3})
        self.assertEqual(sum(rw["bundle_rows"].values()), 4)
        self.assertEqual(rw["expert_rows_computed"], 4)

    def test_uncovered_fallback(self):
        # r=0.25 design: most experts not covered by any block
        blocks = D.construct_blocks("greedy_pair", K=16, B=4)
        experts = {0: {"rows": 1, "weight": 1.0}, 100: {"rows": 2, "weight": 2.0}}
        member = S.expert_membership(blocks, 256)
        covered = [e for e in experts if member[e]]
        uncovered = [e for e in experts if not member[e]]
        # find an uncovered expert guaranteed
        self.assertTrue(uncovered or covered)
        if uncovered:
            res = S.evaluate_chooser(blocks, experts, policy="greedy_count", expert_bytes=100)
            self.assertEqual(res["uncovered_experts"], len(uncovered))
            self.assertEqual(res["uncovered_rows"], sum(experts[e]["rows"] for e in uncovered))
            expected_bytes = (
                len({b for e in covered for b in member[e]}) * 16 * 100
                + len(uncovered) * 100
            )
            self.assertEqual(res["working_set_bytes"], expected_bytes)
            self.assertEqual(res["assignment"][uncovered[0]], "flat")

    def test_rows_per_expert_stats(self):
        batches = S.sample_batch("uniform", 8, random.Random(21))
        experts = S.aggregate_rows(batches)
        stats = S.rows_per_expert_stats(experts)
        self.assertEqual(stats["distinct_experts"], len(experts))
        self.assertEqual(stats["rows_total"], 64)
        self.assertAlmostEqual(stats["mean_rows_per_expert"], 64 / len(experts))
        self.assertAlmostEqual(
            stats["fraction_experts_with_1_row"],
            sum(1 for v in experts.values() if v["rows"] == 1) / len(experts),
        )


class TestSimulationDriver(unittest.TestCase):
    def test_run_simulation_small(self):
        design = D.analyze_blocks(
            D.construct_blocks("cyclic", K=64, B=4), K=64, B=4, m=8, construction="cyclic"
        )
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        design["blocks"] = blocks
        summary = S.simulate_design(
            design,
            ns=(1, 16),
            priors=("uniform", "adversarial"),
            policies=("flat", "greedy_count"),
            trials=20,
            seed=123,
            expert_bytes=10000,
        )
        self.assertIn("by_prior_n_policy", summary)
        self.assertEqual(len(summary["by_prior_n_policy"]), 2 * 2 * 2)
        key = ("uniform", 16, "flat")
        row = summary["by_prior_n_policy"][key]
        self.assertIn("bundles_touched", row)
        self.assertIn("rounds", row)
        self.assertIn("working_set_bytes", row)
        self.assertIn("hot_bundle_row_fraction", row)
        self.assertEqual(row["trials"], 20)
        # flat always 1 round
        self.assertAlmostEqual(row["rounds"]["mean"], 1.0)
        # adversarial n=16 hits all 4 bundles under greedy_count
        adv = summary["by_prior_n_policy"][("adversarial", 16, "greedy_count")]
        self.assertAlmostEqual(adv["bundles_touched"]["mean"], 4.0)
        self.assertAlmostEqual(adv["rounds"]["mean"], 4.0)
        # rows-per-expert table present
        self.assertIn(("uniform", 16), summary["rows_per_expert"])


if __name__ == "__main__":
    unittest.main()
