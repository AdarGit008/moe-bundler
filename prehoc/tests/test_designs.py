import math
import unittest

from prehoc import constants as C
from prehoc import designs as D


class TestConstants(unittest.TestCase):
    def test_locked_reference_numbers(self):
        self.assertEqual(C.NUM_LAYERS, 40)
        self.assertEqual(C.NUM_EXPERTS, 256)
        self.assertEqual(C.TOP_K, 8)
        self.assertEqual(C.HIDDEN, 2048)
        self.assertEqual(C.INTERMEDIATE, 512)
        # gate_up 1024x2048 + down 2048x512
        self.assertEqual(C.EXPERT_PARAMS, 3_145_728)
        self.assertEqual(C.EXPERT_PARAMS, 2 * C.INTERMEDIATE * C.HIDDEN + C.HIDDEN * C.INTERMEDIATE)
        # measured from Q4_K_S GGUF tensor metadata (mean over the 40 main MoE layers)
        self.assertEqual(C.DEFAULT_EXPERT_BYTES, 1_654_784)
        self.assertEqual(C.EXPERT_BYTES_IS_ESTIMATE, False)


class TestConstructions(unittest.TestCase):
    def test_cyclic_r1_is_partition(self):
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        self.assertEqual(len(blocks), 4)
        seen = []
        for b in blocks:
            self.assertEqual(len(b), 64)
            self.assertEqual(len(set(b)), 64)
            self.assertTrue(all(0 <= e < 256 for e in b))
            seen.extend(b)
        self.assertEqual(len(seen), 256)
        self.assertEqual(set(seen), set(range(256)))  # exact partition
        self.assertEqual(len({frozenset(b) for b in blocks}), 4)

    def test_cyclic_r2_perfect_multiplicity_balance(self):
        blocks = D.construct_blocks("cyclic", K=64, B=8)
        counts = [0] * 256
        for b in blocks:
            for e in b:
                counts[e] += 1
        self.assertEqual(set(counts), {2})  # r = 8*64/256 = 2 exactly
        self.assertEqual(len({frozenset(b) for b in blocks}), 8)

    def test_cyclic_r1_k32_b8_partition(self):
        blocks = D.construct_blocks("cyclic", K=32, B=8)
        all_e = sorted(e for b in blocks for e in b)
        self.assertEqual(all_e, list(range(256)))

    def test_greedy_pair_full_coverage_integer_r(self):
        for K, B in [(32, 8), (32, 16), (16, 16), (64, 8)]:
            blocks = D.construct_blocks("greedy_pair", K=K, B=B)
            self.assertEqual(len(blocks), B)
            self.assertEqual(len({frozenset(b) for b in blocks}), B)
            counts = [0] * 256
            for b in blocks:
                self.assertEqual(len(set(b)), K)
                for e in b:
                    counts[e] += 1
            r = B * K // 256
            self.assertTrue(all(c >= 1 for c in counts), f"{K},{B} leaves uncovered")
            # primary greedy objective minimizes coverage count -> balanced integer r
            self.assertEqual(min(counts), r, f"{K},{B} min={min(counts)}")
            self.assertEqual(max(counts), r, f"{K},{B} max={max(counts)}")

    def test_greedy_pair_partial_r_never_duplicates_expert(self):
        # r = 0.25: 64 slot positions, greedy must cover 64 distinct experts (no repeats)
        blocks = D.construct_blocks("greedy_pair", K=16, B=4)
        counts = [0] * 256
        for b in blocks:
            for e in b:
                counts[e] += 1
        self.assertEqual(sum(1 for c in counts if c == 1), 64)
        self.assertEqual(max(counts), 1)

    def test_greedy_triple_distinct_and_balanced(self):
        blocks = D.construct_blocks("greedy_triple", K=16, B=32)
        self.assertEqual(len(blocks), 32)
        self.assertEqual(len({frozenset(b) for b in blocks}), 32)
        counts = [0] * 256
        for b in blocks:
            self.assertEqual(len(set(b)), 16)
            for e in b:
                counts[e] += 1
        self.assertEqual(min(counts), 2)
        self.assertEqual(max(counts), 2)

    def test_random_design_is_distinct_and_sized(self):
        blocks = D.construct_blocks("random", K=32, B=8, seed=7)
        self.assertEqual(len(blocks), 8)
        self.assertEqual(len({frozenset(b) for b in blocks}), 8)
        for b in blocks:
            self.assertEqual(len(set(b)), 32)

    def test_unknown_construction_raises(self):
        with self.assertRaises(ValueError):
            D.construct_blocks("nope", K=16, B=4)


class TestAnalyzer(unittest.TestCase):
    def test_analyze_partition_design_exact_metrics(self):
        blocks = D.construct_blocks("cyclic", K=64, B=4)
        a = D.analyze_blocks(blocks, K=64, B=4, m=8, construction="cyclic")
        self.assertEqual(a["coverage"]["expert_coverage_fraction"], 1.0)
        self.assertTrue(a["coverage"]["layer_fully_covered"])
        self.assertEqual(a["multiplicity"]["min"], 1)
        self.assertEqual(a["multiplicity"]["max"], 1)
        self.assertAlmostEqual(a["multiplicity"]["mean"], 1.0)
        plc = a["coverage"]["per_layer_expert_coverage"]
        self.assertEqual(plc["cells"], 40 * 256)
        self.assertEqual(plc["cells_ge1"], 40 * 256)
        self.assertEqual(plc["count_min"], 1)
        self.assertEqual(plc["count_max"], 1)
        self.assertAlmostEqual(plc["count_mean"], 1.0)
        self.assertAlmostEqual(a["balance"]["max_over_mean"], 1.0)
        self.assertFalse(a["distinctness"]["blocks_distinct"] is False)

        # pair co-occurrence exact for partition: each covered pair appears exactly once
        total_pairs = 4 * math.comb(64, 2)
        self.assertEqual(a["lambda2"]["total_incidences"], total_pairs)
        self.assertEqual(a["lambda2"]["min_all"], 0)  # many pairs in different blocks
        self.assertEqual(a["lambda2"]["max_all"], 1)
        self.assertEqual(a["lambda2"]["min_covered"], 1)
        self.assertEqual(a["lambda2"]["max_covered"], 1)
        self.assertAlmostEqual(a["lambda2"]["covered_fraction"], total_pairs / math.comb(256, 2))
        self.assertAlmostEqual(a["lambda2"]["mean_all"], total_pairs / math.comb(256, 2))

        # triple co-occurrence: partition -> max 1, exact coverage fraction
        total_triples = 4 * math.comb(64, 3)
        self.assertEqual(a["lambda3"]["total_incidences"], total_triples)
        self.assertEqual(a["lambda3"]["max_all"], 1)
        self.assertEqual(a["lambda3"]["min_covered"], 1)
        self.assertAlmostEqual(
            a["lambda3"]["covered_fraction"], total_triples / math.comb(256, 3)
        )
        self.assertAlmostEqual(a["lambda3"]["mean_all"], total_triples / math.comb(256, 3))

    def test_analyze_ram_and_packaging(self):
        blocks = D.construct_blocks("cyclic", K=32, B=16, seed=0)
        eb = 1_654_784
        a = D.analyze_blocks(blocks, K=32, B=16, m=8, construction="cyclic",
                             expert_bytes=eb)
        self.assertAlmostEqual(a["ram"]["duplication_factor"], 2.0)
        # 40 layers * B * K expert copies
        copies = 40 * 16 * 32
        self.assertEqual(a["ram"]["total_resident_expert_copies"], copies)
        self.assertEqual(a["ram"]["total_resident_bytes"], copies * eb)
        # packaging: m=8 -> 5 layer groups -> 16*5=80 physical bundles
        self.assertEqual(a["packaging"]["layer_groups"], 5)
        self.assertEqual(a["packaging"]["physical_bundles"], 80)
        self.assertEqual(a["packaging"]["max_layers_per_bundle"], 8)
        self.assertAlmostEqual(a["packaging"]["experts_per_bundle_avg"], 32 * 8)
        # m=16 -> groups 16,16,8 -> 3 groups -> 48 bundles, avg layers 40/3
        a16 = D.analyze_blocks(blocks, K=32, B=16, m=16, construction="cyclic",
                               expert_bytes=eb)
        self.assertEqual(a16["packaging"]["layer_groups"], 3)
        self.assertEqual(a16["packaging"]["physical_bundles"], 48)
        self.assertEqual(a16["packaging"]["max_layers_per_bundle"], 16)
        self.assertEqual(a16["packaging"]["min_layers_per_bundle"], 8)
        self.assertEqual(a16["ram"]["total_resident_bytes"], copies * eb)
        # m=1 -> 40 groups -> 640 bundles, 1 layer each
        a1 = D.analyze_blocks(blocks, K=32, B=16, m=1, construction="cyclic",
                              expert_bytes=eb)
        self.assertEqual(a1["packaging"]["physical_bundles"], 640)
        self.assertEqual(a1["packaging"]["max_layers_per_bundle"], 1)

    def test_analyzer_detects_duplicate_blocks(self):
        b = tuple(range(16))
        blocks = [b, b, tuple(range(16, 32)), tuple(range(32, 48))]
        a = D.analyze_blocks(blocks, K=16, B=4, m=8, construction="cyclic")
        self.assertFalse(a["distinctness"]["blocks_distinct"])
        self.assertFalse(a["distinctness"]["bundles_distinct"])

    def test_analyzer_partial_coverage(self):
        blocks = D.construct_blocks("greedy_pair", K=16, B=4)
        a = D.analyze_blocks(blocks, K=16, B=4, m=8, construction="greedy_pair")
        self.assertFalse(a["coverage"]["layer_fully_covered"])
        self.assertAlmostEqual(a["coverage"]["expert_coverage_fraction"], 64 / 256)
        self.assertEqual(a["coverage"]["uncovered_experts_per_layer"], 192)
        self.assertEqual(a["multiplicity"]["min"], 0)
        self.assertEqual(a["multiplicity"]["max"], 1)

    def test_lambda3_r2_multiplicity_values(self):
        blocks = D.construct_blocks("cyclic", K=32, B=16)  # r=2
        a = D.analyze_blocks(blocks, K=32, B=16, m=8, construction="cyclic")
        self.assertEqual(a["lambda2"]["max_all"], a["lambda2"]["max_covered"])
        self.assertGreaterEqual(a["lambda2"]["max_all"], 2)
        self.assertGreaterEqual(a["lambda3"]["max_all"], 1)
        self.assertEqual(a["lambda3"]["min_all"], 0)


class TestParetoAndShortlist(unittest.TestCase):
    def test_sweep_and_pareto_marks_full_coverage(self):
        entries = D.sweep_designs(
            ks=(16, 32), bs=(4, 8, 16), ms=(1, 8), constructions=("cyclic", "greedy_pair")
        )
        self.assertEqual(len(entries), 2 * 3 * 2 * 2)
        full = [e for e in entries if e["coverage"]["layer_fully_covered"]]
        partial = [e for e in entries if not e["coverage"]["layer_fully_covered"]]
        self.assertTrue(full)
        self.assertTrue(partial)
        for e in full:
            self.assertAlmostEqual(e["ram"]["duplication_factor"], e["ram"]["ram_duplication_factor"])
            self.assertGreaterEqual(e["ram"]["duplication_factor"], 1.0)
        front = D.pareto_frontier(entries)
        self.assertTrue(front)
        self.assertTrue(all(e["coverage"]["layer_fully_covered"] for e in front))
        # frontier must be strictly increasing in ram factor and triple coverage
        front_sorted = sorted(front, key=lambda e: e["ram"]["duplication_factor"])
        for x, y in zip(front_sorted, front_sorted[1:]):
            self.assertLess(x["ram"]["duplication_factor"], y["ram"]["duplication_factor"])

    def test_shortlist_spans_ram_spectrum(self):
        entries = D.sweep_designs(
            ks=(16, 32, 64),
            bs=(4, 8, 16, 32),
            ms=(1, 8, 40),
            constructions=("cyclic", "greedy_pair", "greedy_triple"),
        )
        short = D.shortlist_designs(entries)
        self.assertGreaterEqual(len(short), 3)
        self.assertLessEqual(len(short), 6)
        rvals = {round(e["ram"]["duplication_factor"]) for e in short}
        self.assertIn(1, rvals)
        self.assertTrue(all(e["coverage"]["layer_fully_covered"] for e in short))
        self.assertEqual(len({round(e["ram"]["duplication_factor"]) for e in short}), len(rvals))


if __name__ == "__main__":
    unittest.main()
