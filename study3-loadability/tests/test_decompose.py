"""Unit tests for the loadability decomposition (stdlib unittest; no network).

Run from the project root:   python tests/test_decompose.py

These tests guard the paper's central claim: a raw "model loadability" number is meaningless until
GGUF (wrong-loader format mismatch), gated, and trust_remote_code models are carved out. A GGUF
failure must never be counted as genuine breakage, because that is format fragmentation, not decay.
"""
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import decompose
from src.census import classify


class TestIsGguf(unittest.TestCase):
    def test_detects_gguf_any_case(self):
        self.assertTrue(decompose.is_gguf({"id": "TheBloke/Llama-2-7B-GGUF"}))
        self.assertTrue(decompose.is_gguf({"id": "someone/model-gguf"}))

    def test_non_gguf(self):
        self.assertFalse(decompose.is_gguf({"id": "bert-base-uncased"}))


class TestDecompose(unittest.TestCase):
    def _rows(self):
        # 2 GGUF (one "loads" anyway, one fails) -> both are format mismatch, not decay
        # 1 gated, 1 trust_remote_code -> excluded from loadable-in-principle
        # 3 core: 2 resolve, 1 genuine breakage (unknown_architecture)
        # 1 undecided (loads=None) -> must be dropped from n_decided
        return [
            {"id": "x/foo-GGUF", "loads": False, "cause": "unknown_architecture"},
            {"id": "x/bar.gguf", "loads": True, "cause": None},
            {"id": "x/gated", "loads": False, "cause": "gated_or_auth"},
            {"id": "x/custom", "loads": False, "cause": "needs_trust_remote_code"},
            {"id": "x/ok1", "loads": True, "cause": None},
            {"id": "x/ok2", "loads": True, "cause": None},
            {"id": "x/broken", "loads": False, "cause": "unknown_architecture"},
            {"id": "x/pending", "loads": None, "cause": "resolve_timeout"},
        ]

    def test_undecided_dropped(self):
        out = decompose.decompose(self._rows())
        self.assertEqual(out["n_decided"], 7)  # 8 rows, 1 has loads=None

    def test_gguf_not_counted_as_breakage(self):
        # The whole point: a failing GGUF is wrong-loader, NOT genuine decay.
        out = decompose.decompose(self._rows())
        self.assertEqual(out["strata"]["gguf_wrong_loader"], 2)
        self.assertEqual(out["strata"]["genuine_breakage_non_gguf"], 1)  # only x/broken

    def test_loadable_in_principle_excludes_format_and_auth(self):
        out = decompose.decompose(self._rows())
        lip = out["loadable_in_principle"]
        self.assertEqual(lip["n"], 3)                      # ok1, ok2, broken (no gguf/gated/trc)
        self.assertAlmostEqual(lip["resolvable_rate"], round(2 / 3, 3))
        self.assertEqual(lip["genuine_failure_causes"], {"unknown_architecture": 1})

    def test_strata_partition_decided_rows(self):
        out = decompose.decompose(self._rows())
        s = out["strata"]
        cleanly = out["cleanly_resolvable"]
        # every decided row is in exactly one stratum or is cleanly resolvable;
        # cleanly-resolvable GGUF still counts under gguf, so check the failing partition instead
        decided = out["n_decided"]
        gguf_ok = 1  # x/bar.gguf loads -> counted in gguf stratum but also cleanly resolvable
        self.assertEqual(cleanly, 3)  # bar.gguf, ok1, ok2
        self.assertEqual(s["gated_needs_token"] + s["needs_trust_remote_code"]
                         + s["gguf_wrong_loader"] + s["genuine_breakage_non_gguf"]
                         + (cleanly - gguf_ok), decided)


class TestClassify(unittest.TestCase):
    """The decomposition trusts census.classify to assign causes; pin its key mappings."""
    def test_cause_mapping(self):
        cases = {
            "This model requires you to execute custom code": "needs_trust_remote_code",
            "Repo is gated, access to model awaiting a review": "gated_or_auth",
            "RepositoryNotFound 404 not found": "removed_or_missing",
            "Should have a `model_type` key in its config.json": "unknown_architecture",
            "Max retries exceeded, connection timed out": "network_transient",
            "something unexpected": "other_error",
        }
        for msg, expected in cases.items():
            self.assertEqual(classify(msg), expected, msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
