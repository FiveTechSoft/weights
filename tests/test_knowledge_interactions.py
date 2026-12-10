import copy
import unittest

from engine.knowledge_interactions import ARMS, audit, transitions


def fixture():
    rows = [dict(id=k, split="unseen", relation=rel, expected=[1])
            for rel, prefix in (("capital", "c"), ("region", "r"))
            for k in (prefix+"0", prefix+"1")]
    rows += [dict(id="u0", split="unknown", forbidden=[[1], [2,3]]),
             dict(id="g0", split="general", expected=[4]),
             dict(id="s0", split="same_rel", expected=[5])]
    predictions = {}
    factual_hits = {
        "base": set(), "raw_capital": {"c0","c1"}, "raw_region": {"r0"},
        "raw_both": {"c0","r0","r1"}, "corrected_capital": {"c0","c1"},
        "corrected_region": {"r0"}, "corrected_both": {"c0","c1","r0"},
    }
    for arm in ARMS:
        predictions[arm] = {}
        for row in rows:
            key = row["id"]
            hit = key in factual_hits[arm] or key in ("g0", "s0")
            tokens = [9,9] if key=="u0" else row["expected"] if hit else [9]
            predictions[arm][key] = dict(hit=hit, tokens=tokens)
    return rows, predictions


class TestInteractions(unittest.TestCase):
    def test_net_gain_zero_does_not_hide_loss_and_recovery(self):
        rows, predictions = fixture()
        result = audit(rows, predictions)
        self.assertEqual(result["relations"]["capital"]["rescued_interference_ids"], ["c1"])
        self.assertEqual(result["relations"]["region"]["lost_cooperation_ids"], ["r1"])
        self.assertEqual(result["retrospective_union_hits"], 4)
        self.assertFalse(result["behavior_certified"])
        self.assertEqual(result["unknown"]["corrected_both"]["false_hits"], 0)

    def test_rejects_mismatched_scores_and_ids(self):
        rows, predictions = fixture()
        bad = copy.deepcopy(predictions)
        bad["raw_both"]["c0"]["hit"] = False
        with self.assertRaisesRegex(ValueError, "score inconsistent"):
            audit(rows, bad)
        bad = copy.deepcopy(predictions)
        del bad["raw_both"]["c0"]
        with self.assertRaisesRegex(ValueError, "incomplete prediction arm"):
            audit(rows, bad)
        with self.assertRaisesRegex(ValueError, "duplicate query IDs"):
            audit(rows + [rows[0]], predictions)

    def test_transitions(self):
        result = transitions({"a":True, "b":False, "c":True, "d":False},
                             {"a":False, "b":True, "c":True, "d":False})
        self.assertEqual(result["counts"], dict(retained=1,lost=1,gained=1,unresolved=1))
        self.assertEqual(result["net_gain"], 0)


if __name__ == "__main__":
    unittest.main()
