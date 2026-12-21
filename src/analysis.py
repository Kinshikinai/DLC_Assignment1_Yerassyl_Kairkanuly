"""Step 6: figures and error analysis from the saved scores (nothing is refitted).

Usage: python src/analysis.py <cache_dir> <results_dir> <figures_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

import models as M

NAMES = {"lr": "Logistic Regression", "hgb": "HistGradientBoosting", "mlp": "Residual MLP"}
COL = {"lr": "#257de0", "hgb": "#f47230", "mlp": "#00b894"}
STYLE = {"lr": (0, (1, 1.2)), "hgb": (0, (5, 1.5)), "mlp": "-"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "axes.titlesize": 10,
    "axes.titlelocation": "left", "figure.dpi": 200, "savefig.bbox": "tight"})


def keys(m):
    return [f"{m}_42"] if m == "lr" else [f"{m}_{s}" for s in (42, 1024, 2026)]


def main(cache, out, fig):
    fig.mkdir(exist_ok=True)
    z, S = M.load_splits(cache), np.load(cache / "scores.npz")
    F = json.loads((out / "final.json").read_text())
    rows = pd.DataFrame(F["rows"])
    thr = {f"{r.model}_{r.seed}": r.threshold for r in rows[rows["set"] == "val"].itertuples()}
    meta = pd.read_parquet(cache / "meta.parquet")
    Y = {"val": z["y_val"], "test": z["y_test"], "friday": z["y_shift"]}
    MT = {s: meta[meta["split"] == t].reset_index(drop=True)
          for s, t in (("test", "test"), ("friday", "shift"))}

    # 1 class counts raw vs deduplicated ------------------------------------------------
    raw = pd.Series(dtype=float)
    for i in json.loads((out / "raw_audit.json").read_text()):
        raw = raw.add(pd.Series(i["labels"]), fill_value=0)
    ct = pd.read_csv(out / "class_by_split.csv", index_col=0)
    uniq = ct.sum(axis=1)
    o = raw.sort_values().index
    f, ax = plt.subplots(figsize=(7, 4.4))
    yy = np.arange(len(o))
    ax.barh(yy + .2, raw[o], .36, color="#257de0", label="Raw flows")
    ax.barh(yy - .2, uniq.reindex(o), .36, color="#f47230", label="After deduplication and purging")
    ax.set_xscale("log"); ax.set_yticks(yy, o); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of flows (log scale)"); ax.legend(loc="lower right")
    f.savefig(fig / "classes.png"); plt.close(f)

    # 2 timeline of splits --------------------------------------------------------------
    mg = pd.read_csv(out / "minute_groups.csv", parse_dates=["minute"])
    sc = {"train": "#257de0", "val": "#f47230", "test": "#00b894", "shift": "#6a4ce2"}
    f, ax = plt.subplots(figsize=(7, 2.9))
    days = sorted(mg["minute"].dt.date.unique())
    for s, c in sc.items():
        d = mg[mg["split"] == s]
        yv = np.array([days.index(k) for k in d["minute"].dt.date])
        x = d["minute"].dt.hour + d["minute"].dt.minute / 60
        a = (d["segment"] != "background").to_numpy()
        ax.vlines(x[~a], yv[~a] + .02, yv[~a] + .36, color=c, lw=.75)
        ax.vlines(x[a], yv[a] - .36, yv[a] - .02, color=c, lw=.75)
        ax.plot([], [], color=c, lw=6, label={"train": "Train", "val": "Validation", "test": "Test",
                                              "shift": "Friday shift set"}[s])
    ax.set_yticks(range(5), ["Mon", "Tue", "Wed", "Thu", "Fri"]); ax.invert_yaxis()
    ax.set_xlabel("Capture time (hour). Lower strip of each day: background minutes; upper strip: attack minutes")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0))
    f.savefig(fig / "timeline.png"); plt.close(f)

    # 3 learning curves -----------------------------------------------------------------
    f, ax = plt.subplots(1, 2, figsize=(7, 2.7))
    for (seed, h), ls in zip(F["curves"].items(), ("-", "--", ":")):
        h = pd.DataFrame(h)
        ax[0].plot(h.epoch, h.train_loss, color="#257de0", lw=1.6, ls=ls)
        ax[0].plot(h.epoch, h.val_loss, color="#f47230", lw=1.6, ls=ls)
        ax[1].plot(h.epoch, h.val_pr_auc, color=COL["mlp"], lw=1.8, ls=ls, label=f"seed {seed}")
        b = h.val_pr_auc.idxmax()
        ax[1].plot(h.epoch[b], h.val_pr_auc[b], "o", ms=7, color=COL["mlp"], mec="white", mew=1.2)
    ax[0].plot([], [], color="#257de0", label="Train"); ax[0].plot([], [], color="#f47230", label="Validation")
    ax[0].set_yscale("log")
    ax[0].legend(); ax[1].legend()
    ax[0].set_title("Loss (log scale; line style = seed)"); ax[1].set_title("Validation PR-AUC (dot = restored epoch)")
    for a in ax: a.set_xlabel("Epoch")
    f.tight_layout(); f.savefig(fig / "curves.png"); plt.close(f)

    # 4 threshold sweep -----------------------------------------------------------------
    t, p, r, fpr, f1 = M.sweep(Y["val"], S["mlp_42_val"])
    f, ax = plt.subplots(1, 2, figsize=(7, 2.7))
    for v, c, l in ((p, "#257de0", "Precision"), (r, "#f47230", "Recall"), (f1, "#00b894", "F1")):
        ax[0].plot(t, v, color=c, lw=1.6, label=l)
    ax[0].legend(loc="lower left"); ax[0].set_xlabel("Threshold"); ax[0].set_title("MLP (seed 42) on Validation")
    ax[1].plot(t, fpr, color=INK2, lw=1.6); ax[1].set_yscale("log")
    ax[1].axhline(M.FPR_CAP, color="#dc3c3d", lw=1); ax[1].text(.02, M.FPR_CAP * 1.15, "FPR cap 0.5 %", fontsize=8)
    ax[1].set_xlabel("Threshold"); ax[1].set_title("False-positive rate (log scale)")
    for a in ax:
        a.axvline(thr["mlp_42"], color=INK, lw=1, ls="--")
    ax[1].text(thr["mlp_42"], ax[1].get_ylim()[1], f" t = {thr['mlp_42']:.3f}", ha="right", va="top", fontsize=8)
    f.tight_layout(); f.savefig(fig / "threshold.png"); plt.close(f)

    # 5 precision-recall curves ---------------------------------------------------------
    f, ax = plt.subplots(1, 2, figsize=(7, 3.1), sharey=True)
    for a, s, ttl in ((ax[0], "test", "Test (Mon-Thu)"), (ax[1], "friday", "Friday (unseen attacks)")):
        for m in NAMES:
            k = f"{m}_42_{s}"
            _, p, r, _, _ = M.sweep(Y[s], S[k])
            a.plot(r, p, color=COL[m], ls=STYLE[m], lw=1.8,
                   label=f"{NAMES[m]} ({average_precision_score(Y[s], S[k]):.3f})")
        a.axhline(Y[s].mean(), color=AXIS, lw=1)
        a.set_title(ttl); a.set_xlabel("Recall"); a.set_ylim(0, 1.02)
        a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.2), title="PR-AUC, seed 42", title_fontsize=7)
    ax[0].set_ylabel("Precision"); f.savefig(fig / "pr.png"); plt.close(f)

    # 6 confusion matrices --------------------------------------------------------------
    f, ax = plt.subplots(2, 3, figsize=(7, 4.6))
    for i, s in enumerate(("test", "friday")):
        for j, m in enumerate(NAMES):
            e = M.evaluate(Y[s], S[f"{m}_42_{s}"], thr[f"{m}_42"])
            c = np.array([[e["tn"], e["fp"]], [e["fn"], e["tp"]]])
            n = c / c.sum(1, keepdims=True)
            a = ax[i, j]; a.imshow(n, cmap=BLUES, vmin=0, vmax=1); a.grid(False)
            for u in range(2):
                for w in range(2):
                    a.text(w, u, f"{c[u, w]:,}\n{n[u, w]:.2%}", ha="center", va="center", fontsize=8,
                           color="white" if n[u, w] > .5 else INK)
            a.set_xticks([0, 1], ["Benign", "Attack"]); a.set_yticks([0, 1], ["Benign", "Attack"] if j == 0 else ["", ""])
            a.set_title(f"{NAMES[m]}\n{'Test' if s == 'test' else 'Friday'}", fontsize=8.5)
            if j == 0: a.set_ylabel("True class")
            if i == 1: a.set_xlabel("Predicted class")
    f.tight_layout(); f.savefig(fig / "confusion.png"); plt.close(f)

    # 7 degradation under rate shift ----------------------------------------------------
    f, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    x = [1, 2, 4, 10]
    for m in NAMES:
        g = rows[rows.model == m].groupby("set")
        for a, c in ((ax[0], "pr_auc"), (ax[1], "fpr")):
            mu = [g[c].mean()[s] for s in ("test", "rate_x2", "rate_x4", "rate_x10")]
            sd = [0 if m == "lr" else g[c].std()[s] for s in ("test", "rate_x2", "rate_x4", "rate_x10")]
            a.errorbar(x, mu, sd, color=COL[m], ls=STYLE[m], lw=1.8, marker="o", ms=5.5, mec="white",
                       capsize=2, label=NAMES[m])
    for a in ax:
        a.set_xscale("log"); a.set_xticks(x, [f"x{k}" for k in x]); a.minorticks_off(); a.set_xlabel("Traffic speed-up of the Test set")
    ax[0].set_title("PR-AUC"); ax[1].set_title("False-positive rate at the locked threshold")
    ax[0].set_ylim(0, 1); ax[1].set_ylim(0)
    h, l = ax[0].get_legend_handles_labels()
    f.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.06)); f.tight_layout()
    f.savefig(fig / "rate_shift.png"); plt.close(f)

    # ---------------------------------------------------------------- tables for the text
    rec = {}
    for s in ("test", "friday"):
        lab = MT[s]["Label"]
        for l in sorted(lab.unique()):
            if l == "BENIGN": continue
            k = (lab == l).to_numpy()
            rec[f"{s}|{l}"] = dict(n=int(k.sum()), **{
                m: [float((S[f"{q}_{s}"][k] >= thr[q]).mean()) for q in keys(m)] for m in NAMES})
    # false positives of the seed-42 models: where do they come from?
    fp = {}
    for s in ("test", "friday"):
        d = MT[s]; ben = (d["Label"] == "BENIGN").to_numpy()
        for m in NAMES:
            hit = ben & (S[f"{m}_42_{s}"] >= thr[f"{m}_42"])
            q = d[hit]
            fp[f"{s}|{m}"] = dict(
                total=int(hit.sum()), by_capture=q["capture"].value_counts().head(5).to_dict(),
                by_port={int(a): int(b) for a, b in q["Destination Port"].value_counts().head(6).items()},
                by_dst=q["Destination IP"].value_counts().head(4).to_dict(),
                top_minutes={str(a): int(b) for a, b in q["ts"].dt.floor("min").value_counts().head(5).items()})
    # MLP vs tree disagreement
    dis = {}
    for s in ("test", "friday"):
        a, b = S[f"mlp_42_{s}"] >= thr["mlp_42"], S[f"hgb_42_{s}"] >= thr["hgb_42"]
        lab = MT[s]["Label"]
        dis[s] = dict(mlp_only=lab[a & ~b].value_counts().to_dict(), hgb_only=lab[~a & b].value_counts().to_dict())
    # geometry: share of attack-class neighbours in Train for every class (15-NN, scaled space)
    rng = np.random.default_rng(0)
    tr = meta[meta["split"] == "train"]["Label"].to_numpy()
    pos, neg = np.flatnonzero(tr != "BENIGN"), np.flatnonzero(tr == "BENIGN")
    small = np.flatnonzero(~np.isin(tr, ["BENIGN", "DoS Hulk"]))
    ix = np.r_[small, rng.choice(np.flatnonzero(tr == "DoS Hulk"), 15000, False), rng.choice(neg, 90000, False)]
    nn = NearestNeighbors(n_neighbors=15, n_jobs=6).fit(z["X_train"][ix])
    geo = {}
    for s in ("test", "friday"):
        lab, Xs = MT[s]["Label"].to_numpy(), z["X_test" if s == "test" else "X_shift"]
        for l in np.unique(lab):
            k = np.flatnonzero(lab == l)
            k = rng.choice(k, min(400, len(k)), False)
            dist, nb = nn.kneighbors(Xs[k])
            geo[f"{s}|{l}"] = dict(n=len(k), attack_neighbour_share=float((tr[ix][nb] != "BENIGN").mean()),
                                   median_dist=float(np.median(dist[:, 0])))
    (out / "errors.json").write_text(json.dumps(
        dict(recall=rec, false_positives=fp, disagreement=dis, geometry=geo, thresholds=thr), indent=1))
    print(json.dumps(dict(recall=rec, false_positives=fp, disagreement=dis, geometry=geo, thresholds=thr)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
