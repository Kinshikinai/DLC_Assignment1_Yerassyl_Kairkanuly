"""Step 7: flow-level evidence for the error cases (raw feature medians, scores, thresholds).

Usage: python src/cases.py <cache_dir> <results_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import models as M

SHOW = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
        "Total Length of Bwd Packets", "Flow Packets/s", "Flow IAT Mean", "Fwd IAT Max",
        "Bwd Packet Length Std", "Fwd Packet Length Max", "Idle Mean"]


def main(cache, out):
    z, S = M.load_splits(cache), np.load(cache / "scores.npz")
    thr = json.loads((out / "errors.json").read_text())["thresholds"]
    meta = pd.read_parquet(cache / "meta.parquet")
    feats = list(z["features"])
    pick = [feats.index(c) for c in SHOW]
    res, med = {}, {}
    # log-scale training data are un-scaled only for the medians of the attack classes
    tr = meta[meta["split"] == "train"].reset_index(drop=True)
    import joblib
    pre = joblib.load(cache / "preprocessor.joblib")
    mu, sd = pre["scale"].mean_, pre["scale"].scale_
    for l in ("BENIGN", "DoS Hulk", "DoS slowloris", "DoS Slowhttptest"):
        k = (tr["Label"] == l).to_numpy()
        v = z["X_train"][k][:, pick] * sd[pick] + mu[pick]
        med[f"train {l}"] = np.median(np.sign(v) * np.expm1(np.abs(v)), 0)
    M_ = {"test": meta[meta["split"] == "test"].reset_index(drop=True),
          "friday": meta[meta["split"] == "shift"].reset_index(drop=True),
          "val": meta[meta["split"] == "val"].reset_index(drop=True)}
    R = {"test": z["R_test"], "friday": z["R_shift"], "val": z["R_val"]}
    models = [k for k in thr]

    def case(name, s, mask):
        med[name] = np.median(R[s][mask][:, pick], 0)
        q = {m: [round(float(v), 4) for v in np.quantile(S[f"{m}_{s}"][mask], [.05, .5, .95])] for m in models}
        res[name] = dict(n=int(mask.sum()), score_q05_q50_q95=q, unique_rows=int(len(np.unique(R[s][mask], axis=0))),
                         flagged={m: int((S[f"{m}_{s}"][mask] >= thr[m]).sum()) for m in models})

    lt, lf = M_["test"]["Label"], M_["friday"]["Label"]
    a = lambda m, s: S[f"{m}_{s}"] >= thr[m]
    sl = (lt == "DoS Slowhttptest").to_numpy()
    case("slowhttptest missed by MLP42, caught by HGB42", "test", sl & ~a("mlp_42", "test") & a("hgb_42", "test"))
    case("slowhttptest caught by both", "test", sl & a("mlp_42", "test") & a("hgb_42", "test"))
    case("val slowhttptest", "val", (M_["val"]["Label"] == "DoS Slowhttptest").to_numpy())
    lo = (lt == "DoS slowloris").to_numpy()
    case("slowloris caught by MLP42, missed by HGB42", "test", lo & a("mlp_42", "test") & ~a("hgb_42", "test"))
    case("ssh missed by both", "test", (lt == "SSH-Patator").to_numpy() & ~a("mlp_42", "test") & ~a("hgb_42", "test"))
    case("bot", "friday", (lf == "Bot").to_numpy())
    dd = (lf == "DDoS").to_numpy()
    case("ddos caught by HGB42, missed by MLP42", "friday", dd & ~a("mlp_42", "friday") & a("hgb_42", "friday"))
    case("ddos missed by both", "friday", dd & ~a("mlp_42", "friday") & ~a("hgb_42", "friday"))
    case("portscan", "friday", (lf == "PortScan").to_numpy())
    f = M_["friday"]
    ben = (f["Label"] == "BENIGN").to_numpy()
    atk_ip = "172.16.0.1"
    rev = ben & ((f["Destination IP"] == atk_ip) | (f["Source IP"] == atk_ip)).to_numpy()
    case("friday BENIGN with attacker address", "friday", rev)
    res["friday BENIGN with attacker address"]["by_capture"] = f[rev]["capture"].value_counts().to_dict()
    res["friday BENIGN with attacker address"]["dst_is_attacker"] = int((f[rev]["Destination IP"] == atk_ip).sum())
    res["attack source addresses"] = {l: g["Source IP"].value_counts().head(2).to_dict()
                                      for l, g in f[~ben].groupby("Label")}
    t = M_["test"]
    fp = (t["Label"] == "BENIGN").to_numpy() & a("hgb_42", "test")
    case("test false positives HGB42", "test", fp)
    fpl = (t["Label"] == "BENIGN").to_numpy() & a("lr_42", "test")
    case("test false positives LR", "test", fpl)
    # threshold sensitivity: recall on Test if Test itself had set the threshold rule (diagnostic only)
    res["oracle"] = {m: M.evaluate(z["y_test"], S[f"{m}_test"], M.pick_threshold(z["y_test"], S[f"{m}_test"]))
                     for m in models}
    res["friday recall at FPR<=0.5% (diagnostic)"] = {
        m: M.evaluate(z["y_shift"], S[f"{m}_friday"], M.pick_threshold(z["y_shift"], S[f"{m}_friday"]))["recall"]
        for m in models}
    tab = pd.DataFrame(med, index=SHOW).T
    tab.to_csv(out / "case_medians.csv")
    (out / "cases.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 50)
    print(tab.round(1).to_string()); print(json.dumps(res, default=float))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
