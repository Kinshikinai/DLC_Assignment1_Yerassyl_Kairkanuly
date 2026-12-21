"""Step 9: do the residual connection and the cosine schedule help? (Validation only)

Each choice is removed on its own; all other settings are the tuned ones.
Usage: python src/arch_ablation.py <cache_dir> <results_dir> <workers> <threads>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import models as M

SEEDS = (42, 1024, 2026)


class PlainBlock(M.ResidualBlock):
    """The same layers and parameter count without the skip connection."""

    def forward(self, x):
        return self.body(x)


VARIANTS = {"residual + cosine (final model)": {},
            "no residual connection": {"block": PlainBlock},
            "constant learning rate": {"cosine": False}}


def run(job):
    name, seed, cache, cfg, threads = job
    import torch
    torch.set_num_threads(threads)
    z = M.load_splits(cache)
    _, hist = M.train_mlp(z["X_train"], z["y_train"], z["X_val"], z["y_val"], seed=seed, **cfg, **VARIANTS[name])
    best = max(hist, key=lambda h: h["val_pr_auc"])
    row = dict(variant=name, seed=seed, val_pr_auc=best["val_pr_auc"], best_epoch=best["epoch"])
    print(row, flush=True)
    return row


if __name__ == "__main__":
    cache, out, workers, threads = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    cfg = json.loads((out / "final.json").read_text())["config"]["mlp"]
    jobs = [(v, s, cache, cfg, threads) for v in VARIANTS for s in SEEDS]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run, jobs))
    (out / "arch_ablation.json").write_text(json.dumps(rows, indent=1))
