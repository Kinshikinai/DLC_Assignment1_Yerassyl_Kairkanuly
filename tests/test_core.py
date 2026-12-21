"""Checks on small synthetic data and on the saved results; the dataset is not needed.

Run: python -m unittest discover tests
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import models as M  # noqa: E402
from final import RATE_FEATS, TIME_FEATS, speed_up  # noqa: E402
from load import parse_time  # noqa: E402
from split import cut_minutes, session_key, tuple_key  # noqa: E402


def flows(starts, durations, reverse=()):
    d = pd.DataFrame({"ts": pd.Timestamp("2017-07-04 10:00") + pd.to_timedelta(starts, unit="s"),
                      "Flow Duration": np.array(durations) * 1e6, "Protocol": 6})
    a, b = ("10.0.0.1", 5000), ("10.0.0.2", 80)
    ends = [(b, a) if i in reverse else (a, b) for i in range(len(d))]
    d["Source IP"], d["Source Port"] = [e[0][0] for e in ends], [e[0][1] for e in ends]
    d["Destination IP"], d["Destination Port"] = [e[1][0] for e in ends], [e[1][1] for e in ends]
    return d


class Split(unittest.TestCase):
    def test_afternoon_hours_are_shifted(self):
        t = parse_time(pd.Series(["4/7/2017 2:10", "04/07/2017 09:05:30"]))
        self.assertEqual([str(x) for x in t], ["2017-07-04 14:10:00", "2017-07-04 09:05:30"])

    def test_session_joins_both_directions_and_breaks_on_long_gap(self):
        d = flows([0, 60, 1000], [1, 1, 1], reverse=(1,))
        k = session_key(d, tuple_key(d)).tolist()
        self.assertEqual(k[0], k[1])
        self.assertNotEqual(k[1], k[2])

    def test_long_flow_keeps_session_open(self):
        d = flows([0, 400], [350, 1])
        self.assertEqual(session_key(d, tuple_key(d)).nunique(), 1)

    def test_cut_is_chronological(self):
        c = cut_minutes(pd.Series([10] * 20))
        self.assertEqual((c.count("train"), c.count("val"), c.count("test")), (14, 3, 3))
        self.assertEqual(c, ["train"] * 14 + ["val"] * 3 + ["test"] * 3)
        self.assertEqual(cut_minutes(pd.Series([1, 1, 1])), ["train", "val", "test"])


class Models(unittest.TestCase):
    def test_threshold_respects_fpr_cap(self):
        r = np.random.default_rng(0)
        y = (r.random(20000) < .05).astype("int8")
        s = np.clip(.3 * y + r.normal(.3, .15, len(y)), 0, 1)
        self.assertLessEqual(M.evaluate(y, s, M.pick_threshold(y, s))["fpr"], M.FPR_CAP)

    def test_sweep_matches_evaluate(self):
        y, s = np.array([0, 1, 0, 1, 1]), np.array([.1, .4, .4, .8, .9])
        t, p, r, fpr, _ = M.sweep(y, s)
        for i, v in enumerate(t):
            e = M.evaluate(y, s, v)
            self.assertAlmostEqual(e["precision"], p[i])
            self.assertAlmostEqual(e["recall"], r[i])
            self.assertAlmostEqual(e["fpr"], fpr[i])

    def test_preprocessor_uses_train_statistics_only(self):
        r = np.random.default_rng(0)
        tr = r.lognormal(size=(500, 3))
        tr[0, 0] = np.nan
        pre = M.make_preprocessor().fit(tr)
        a = pre.transform(tr[:5])
        pre.transform(tr * 1000)
        np.testing.assert_array_equal(a, pre.transform(tr[:5]))
        self.assertTrue(np.isfinite(a).all())

    def test_training_learns_and_restores_best_epoch(self):
        r = np.random.default_rng(0)
        X = r.normal(size=(3000, 6)).astype("float32")
        y = (X[:, 0] * X[:, 1] > .8).astype("int8")
        for loss in ("wbce", "focal"):
            net, h = M.train_mlp(X[:2000], y[:2000], X[2000:], y[2000:], loss=loss, epochs=12, batch=128, lr=3e-3)
            ap = M.average_precision_score(y[2000:], M.mlp_scores(net, X[2000:]))
            self.assertAlmostEqual(ap, max(e["val_pr_auc"] for e in h), places=5)
            self.assertGreater(ap, 2 * y.mean())

    def test_speed_up(self):
        f = TIME_FEATS + RATE_FEATS + ["Total Fwd Packets"]
        R = speed_up(np.full((2, len(f)), 8.0), f, 4)
        self.assertTrue((R[:, :len(TIME_FEATS)] == 2).all())
        self.assertTrue((R[:, len(TIME_FEATS):-1] == 32).all())
        self.assertTrue((R[:, -1] == 8).all())


class SavedResults(unittest.TestCase):
    def test_no_overlap(self):
        log = json.loads((ROOT / "results/split_log.json").read_text())
        for v in log["overlap"].values():
            self.assertEqual((v["session_keys"], v["capture_minutes"]), (0, 0))

    def test_metrics_follow_from_counts(self):
        for r in json.loads((ROOT / "results/final.json").read_text())["rows"]:
            self.assertAlmostEqual(r["recall"], r["tp"] / (r["tp"] + r["fn"]))
            self.assertAlmostEqual(r["fpr"], r["fp"] / (r["fp"] + r["tn"]))

    def test_checkpoints_load(self):
        for s in (42, 1024, 2026):
            net = M.ResidualMLP(51)
            net.load_state_dict(torch.load(ROOT / f"results/mlp_seed{s}.pt"))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 40961)


if __name__ == "__main__":
    unittest.main()
