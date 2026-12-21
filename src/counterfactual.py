"""Step 8: which features make the MLP miss DDoS flows that the tree detects? (Case 3)

One feature group at a time is replaced by the median of DoS Hulk in Train (scaled space).
A second check slows the flows down (times * f, rates / f) with sizes unchanged.
Usage: python src/counterfactual.py <cache_dir> <results_dir>
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import models as M
from final import RATE_FEATS, TIME_FEATS, speed_up


def main(cache, out):
    z, S = M.load_splits(cache), np.load(cache / "scores.npz")
    thr = json.loads((out / "errors.json").read_text())["thresholds"]
    pre = joblib.load(cache / "preprocessor.joblib")
    meta = pd.read_parquet(cache / "meta.parquet")
    lab = meta.loc[meta["split"] == "shift", "Label"].to_numpy()
    k = np.flatnonzero((lab == "DDoS") & (S["mlp_42_friday"] < thr["mlp_42"]) & (S["hgb_42_friday"] >= thr["hgb_42"]))
    k = np.random.default_rng(0).choice(k, 10_000, False)
    nets = {}
    for seed in (42, 1024, 2026):
        nets[f"mlp_{seed}"] = net = M.ResidualMLP(len(z["features"]))
        net.load_state_dict(torch.load(out / f"mlp_seed{seed}.pt"))
    tree = joblib.load(cache / "hgb_42.joblib")

    def rate(X):
        r = {m: float((M.mlp_scores(net, X) >= thr[m]).mean()) for m, net in nets.items()}
        r["hgb_42"] = float((tree.predict_proba(X)[:, 1] >= thr["hgb_42"]).mean())
        return r

    feats = list(z["features"])
    X = z["X_shift"][k]
    hulk = np.median(z["X_train"][(meta.loc[meta["split"] == "train", "Label"] == "DoS Hulk").to_numpy()], 0)
    flags = [f for f in feats if "Flag" in f]
    size = [f for f in feats if "Length" in f or "Size" in f or f == "act_data_pkt_fwd"]
    groups = {"none (original flows)": [], "times": TIME_FEATS, "rates": RATE_FEATS, "times + rates": TIME_FEATS + RATE_FEATS,
              "TCP flags": flags, "forward sizes": [f for f in size if "Bwd" not in f and "Fwd" in f or f == "act_data_pkt_fwd"],
              "backward sizes": [f for f in size if "Bwd" in f],
              "overall sizes": [f for f in size if "Bwd" not in f and "Fwd" not in f and f != "act_data_pkt_fwd"],
              "packet counts and ratio": ["Total Fwd Packets", "Total Backward Packets", "Down/Up Ratio"]}
    groups["all sizes"] = size
    groups["times + rates + flags"] = TIME_FEATS + RATE_FEATS + flags
    res = {"swap": [], "slowdown": []}
    for g, cols in groups.items():
        A = X.copy()
        ix = [feats.index(c) for c in cols]
        A[:, ix] = hulk[ix]
        res["swap"].append(dict(replaced=g, n_features=len(ix), **rate(A)))
        print(res["swap"][-1])
    single = []
    for i, f in enumerate(feats):
        A = X.copy(); A[:, i] = hulk[i]
        single.append((f, float(np.median(X[:, i])), float(hulk[i]),
                       *[float((M.mlp_scores(n, A) >= thr[m]).mean()) for m, n in nets.items()]))
    single.sort(key=lambda r: -np.mean(r[3:]))
    res["single"] = single[:12]
    for r in res["single"]:
        print([round(x, 3) if isinstance(x, float) else x for x in r])
    for f in (1, 10, 100):
        P = np.clip(pre.transform(speed_up(z["R_shift"][k], feats, 1 / f)), -10, 10).astype("float32")
        res["slowdown"].append(dict(factor=f, **rate(P)))
        print(res["slowdown"][-1])
    (out / "counterfactual.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
