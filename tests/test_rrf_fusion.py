import unittest

from rrf_fusion import add_ranked_list


class RRFFusionTests(unittest.TestCase):
    def test_only_best_rank_per_source_contributes(self):
        fused = {}
        dense = [
            {"text": "Repeated passage", "score": 0.9},
            {"text": "Repeated\n  passage", "score": 0.8},
            {"text": "Shared passage", "score": 0.7},
        ]
        bm25 = [{"text": "Shared passage", "score": 5.0}]

        add_ranked_list(fused, dense, "dense", weight=1.0, rrf_k=60)
        add_ranked_list(fused, bm25, "bm25", weight=1.0, rrf_k=60)

        repeated = fused["Repeated passage"]
        shared = fused["Shared passage"]
        self.assertGreater(shared["rrf_score"], repeated["rrf_score"])
        self.assertAlmostEqual(shared["rrf_score"], 1 / 63 + 1 / 61)
        self.assertAlmostEqual(repeated["rrf_score"], 1 / 61)
        self.assertEqual(repeated["dense_rank"], 1)
        self.assertEqual(repeated["dense_score"], 0.9)


if __name__ == "__main__":
    unittest.main()
