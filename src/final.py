"""Step 4: final fits with the tuned settings, one model at a time on an idle machine.

Usage: python src/final.py <cache_dir> <results_dir>
Thresholds are fixed on Validation, then applied unchanged to Test, Friday and the
rate-perturbed copies of Test.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import models as M

SEEDS = [42, 1024, 2026]
THREADS = 6  # physical cores, the same for every model
RATES = [2, 4, 10]
TIME_FEATS = ["Flow Duration", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
              "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
              "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
              "Active Mean", "Active Std", "Active Min", "Idle Mean", "Idle Std"]
RATE_FEATS = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]


def speed_up(R, features, k):
    """Same packets and bytes sent k times faster: times / k, rates * k."""
    R, f = R.astype("float64").copy(), list(features)
    R[:, [f.index(c) for c in TIME_FEATS]] /= k
    R[:, [f.index(c) for c in RATE_FEATS]] *= k
    return R


def main(cache, out):
    z = M.load_splits(cache)
    pre = joblib.load(f"{cache}/preprocessor.joblib")
    best = {k: json.loads((out / f"tune_{k}.json").read_text())[0] for k in ("lr", "hgb", "mlp")}
    cfg = {"lr": {"C": best["lr"]["C"]},
           "hgb": {k: best["hgb"][k] for k in ("max_depth", "min_samples_leaf", "learning_rate")},
           "mlp": {k: best["mlp"][k] for k in ("lr", "weight_decay", "loss")}}
    X, y, Xv, yv = z["X_train"], z["y_train"], z["X_val"], z["y_val"]
    sets = {"val": (Xv, yv), "test": (z["X_test"], z["y_test"]), "friday": (z["X_shift"], z["y_shift"])}
    for k in RATES:
        P = np.clip(pre.transform(speed_up(z["R_test"], z["features"], k)), -10, 10)
        sets[f"rate_x{k}"] = (P.astype("float32"), z["y_test"])

    rows, scores, curves = [], {}, {}
    torch.set_num_threads(THREADS)
    with threadpool_limits(THREADS):
        for name in ("lr", "hgb", "mlp"):
            for seed in ([42] if name == "lr" else SEEDS):
                t0 = time.perf_counter()
                if name == "mlp":
                    model, hist = M.train_mlp(X, y, Xv, yv, seed=seed, **cfg["mlp"])
                    curves[str(seed)] = hist
                    fn = lambda A, m=model: M.mlp_scores(m, A)
                    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                    torch.save(model.state_dict(), out / f"mlp_seed{seed}.pt")
                else:
                    model = M.make_lr(**cfg["lr"]) if name == "lr" else M.make_hgb(**cfg["hgb"], seed=seed)
                    model.fit(X, y)
                    fn = lambda A, m=model: m.predict_proba(A)[:, 1]
                    params = X.shape[1] + 1 if name == "lr" else None
                    joblib.dump(model, f"{cache}/{name}_{seed}.joblib")
                train_s = time.perf_counter() - t0
                sv = fn(Xv)
                thr = M.pick_threshold(yv, sv)
                ms = M.latency(fn, sets["test"][0])
                for sname, (A, b) in sets.items():
                    s = sv if sname == "val" else fn(A)
                    scores[f"{name}_{seed}_{sname}"] = s.astype("float32")
                    rows.append(dict(model=name, seed=seed, set=sname, threshold=thr, train_s=train_s,
                                     ms_per_1000=ms, params=params, **M.evaluate(b, s, thr)))
                    if sname in ("test", "friday"):
                        print(name, seed, sname, {k: round(v, 4) for k, v in rows[-1].items()
                                                  if isinstance(v, float)}, flush=True)
    np.savez_compressed(cache / "scores.npz", **scores)
    (out / "final.json").write_text(json.dumps(
        dict(config=cfg, rows=rows, curves=curves, threads=THREADS), indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
