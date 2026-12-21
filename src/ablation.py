"""Step 5: how much would leakage have flattered the results? (tree baseline only)

a) leak-free split (reference)
b) leak-free split + the three TCP-stack fingerprint columns
c) the same Monday-Thursday rows, shuffled at random into Train/Val/Test

Usage: python src/ablation.py <cache_dir> <results_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

import models as M


def main(cache, out):
    z = M.load_splits(cache)
    cfg = json.loads((out / "final.json").read_text())["config"]["hgb"]
    P = {s: (z[f"X_{s}"], z[f"y_{s}"]) for s in ("train", "val", "test", "shift")}
    Q = {s: (np.hstack([P[s][0], z[f"F_{s}"]]), P[s][1]) for s in P}
    X = np.vstack([P[s][0] for s in ("train", "val", "test")])
    y = np.concatenate([P[s][1] for s in ("train", "val", "test")])
    o = np.random.default_rng(42).permutation(len(y))
    a, b = len(P["train"][1]), len(P["train"][1]) + len(P["val"][1])
    R = {"train": (X[o[:a]], y[o[:a]]), "val": (X[o[a:b]], y[o[a:b]]),
         "test": (X[o[b:]], y[o[b:]]), "shift": P["shift"]}
    rows = []
    for name, D in (("leak-free split", P), ("leak-free + fingerprint columns", Q),
                    ("random row split", R)):
        m = M.make_hgb(**cfg).fit(*D["train"])
        sv = m.predict_proba(D["val"][0])[:, 1]
        t = M.pick_threshold(D["val"][1], sv)
        for s in ("test", "shift"):
            e = M.evaluate(D[s][1], m.predict_proba(D[s][0])[:, 1], t)
            rows.append(dict(variant=name, set=s, attack_rate=float(D[s][1].mean()), **e))
            print(rows[-1], flush=True)
    (out / "ablation.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
