"""Step 3: validation-only hyperparameter search. Test and shift data are never loaded.

Usage: python src/tune.py <lr|hgb|mlp> <cache_dir> <results_dir> <workers> <threads>
"""
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GRIDS = {
    "lr": [dict(C=c) for c in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)],
    "hgb": [dict(max_depth=d, min_samples_leaf=m, learning_rate=l)
            for d, m, l in itertools.product((3, 6, 10), (20, 200), (0.03, 0.1))],
    "mlp": [dict(lr=l, weight_decay=w, loss=k)
            for l, w, k in itertools.product((3e-4, 1e-3, 3e-3), (1e-4, 1e-2), ("wbce", "focal"))],
}


def run(job):
    kind, cfg, cache, threads = job
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score
    from threadpoolctl import threadpool_limits

    import models as M
    torch.set_num_threads(threads)
    z = np.load(f"{cache}/splits.npz")
    X, y, Xv, yv = (z[k] for k in ("X_train", "y_train", "X_val", "y_val"))
    t = time.time()
    row = dict(cfg)
    with threadpool_limits(threads):
        if kind == "mlp":
            model, hist = M.train_mlp(X, y, Xv, yv, **cfg)
            s = M.mlp_scores(model, Xv)
            row["best_epoch"] = int(np.argmax([h["val_pr_auc"] for h in hist])) + 1
        else:
            model = M.make_lr(**cfg) if kind == "lr" else M.make_hgb(**cfg)
            s = model.fit(X, y).predict_proba(Xv)[:, 1]
            if kind == "lr":
                row["iterations"] = int(model.n_iter_[0])
    m = M.evaluate(yv, s, M.pick_threshold(yv, s))
    row.update(val_pr_auc=average_precision_score(yv, s), val_recall=m["recall"],
               val_precision=m["precision"], val_fpr=m["fpr"], seconds=round(time.time() - t, 1))
    print(row, flush=True)
    return row


if __name__ == "__main__":
    kind, cache, out, workers, threads = sys.argv[1], sys.argv[2], Path(sys.argv[3]), *map(int, sys.argv[4:6])
    os.environ["OMP_NUM_THREADS"] = str(threads)
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run, [(kind, c, cache, threads) for c in GRIDS[kind]]))
    rows.sort(key=lambda r: -r["val_pr_auc"])
    (out / f"tune_{kind}.json").write_text(json.dumps(rows, indent=1))
    print("BEST", rows[0])
