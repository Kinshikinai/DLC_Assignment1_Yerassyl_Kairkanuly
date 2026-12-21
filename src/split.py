"""Step 2: feature audit, leak-free split, purging, train-only preprocessing.

Usage: python src/split.py <cache_dir> <results_dir>

Regime:   Monday-Thursday -> Train/Val/Test (70/15/15); Friday -> untouched shift set.
Split:    every capture-minute belongs to one segment = (capture, dominant attack in
          that minute, or background). Inside each segment whole minutes are cut
          chronologically at 70 % and 85 % of the flows. No row is ever shuffled.
Session:  chain of flows with the same (date, unordered ip:port endpoints, protocol) whose
          idle gap is <= 120 s, the CICFlowMeter flow timeout. A longer gap means the port
          was recycled for a new connection (DoS tools do this every few minutes).
Purge:    a session may live in one split only; the part after a cut is removed.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from models import make_preprocessor

META = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port",
        "Label", "ts", "capture"]
SPLITS = ["train", "val", "test", "shift"]
# TCP-stack settings of the sending host, i.e. a fingerprint of the testbed machine
FINGERPRINT = ["Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]


BACKGROUND_CUTS = (.667, .833)


def tuple_key(df):
    a = df["Source IP"] + ":" + df["Source Port"].astype(str)
    b = df["Destination IP"] + ":" + df["Destination Port"].astype(str)
    lo, hi = a.where(a < b, b), b.where(a < b, a)
    return pd.util.hash_pandas_object(
        df["ts"].dt.strftime("%Y%m%d") + "|" + lo + "|" + hi + "|" + df["Protocol"].astype(str),
        index=False)


def session_key(df, tkey, timeout=120, clock_error=60):
    """Split every 5-tuple into sessions at idle gaps > timeout (+ minute rounding)."""
    d = pd.DataFrame({"k": tkey, "ts": df["ts"]})
    d["end"] = d["ts"] + pd.to_timedelta(df["Flow Duration"].clip(lower=0), unit="us")
    d = d.sort_values(["k", "ts"], kind="stable")
    gap = (d["ts"] - d["end"].shift()).dt.total_seconds()
    new = (d["k"] != d["k"].shift()) | (gap > timeout + clock_error)
    return new.cumsum().reindex(df.index)


def cut_minutes(weights: pd.Series, a=.70, b=.85):
    """Chronological 70/15/15 cut of whole minutes, >= 1 minute per split when possible."""
    n = len(weights)
    if n < 3:
        return ["train"] * n
    cum = (weights.cumsum() / weights.sum()).to_numpy()
    i = int(np.clip(np.abs(cum - a).argmin() + 1, 1, n - 2))
    j = int(np.clip(np.abs(cum - b).argmin() + 1, i + 1, n - 1))
    return ["train"] * i + ["val"] * (j - i) + ["test"] * (n - j)


def assign_splits(df):
    minute = df["ts"].dt.floor("min")
    atk = df[df["Label"] != "BENIGN"]
    counts = atk.groupby(["capture", minute[atk.index], "Label"]).size().rename("n").reset_index()
    dom = counts.sort_values("n").drop_duplicates(["capture", "ts"], keep="last")
    seg = {(r.capture, r.ts): r.Label for r in dom.itertuples()}
    keys = pd.MultiIndex.from_arrays([df["capture"], minute])
    uniq = keys.unique()
    table = pd.DataFrame({"capture": uniq.get_level_values(0), "minute": uniq.get_level_values(1)})
    table["segment"] = [seg.get(k, "background") for k in uniq]
    size = df.groupby(["capture", minute]).size()
    atk_size = atk.groupby(["capture", minute[atk.index]]).size()
    table["flows"] = [size[k] for k in uniq]
    table["attacks"] = [atk_size.get(k, 0) for k in uniq]
    table = table.sort_values(["capture", "segment", "minute"]).reset_index(drop=True)
    table["split"] = "shift"
    for (cap, s), g in table[~table["capture"].str.startswith("Friday")].groupby(["capture", "segment"]):
        if s == "background":   # cut slightly earlier: purging later shrinks Val and Test
            table.loc[g.index, "split"] = cut_minutes(g["flows"], *BACKGROUND_CUTS)
        else:
            table.loc[g.index, "split"] = cut_minutes(g["attacks"])
    lut = table.set_index(["capture", "minute"])["split"]
    return lut.reindex(keys).to_numpy(), table


def feature_audit(tr, feats):
    """Train-only audit: missing, variance, target separability, capture fingerprinting."""
    y = (tr["Label"] != "BENIGN").to_numpy()
    s = tr.sample(min(200_000, len(tr)), random_state=0)
    ys = (s["Label"] != "BENIGN").to_numpy()
    ben = s[~ys]
    camp = []
    for (cap, lab), g in tr[y].groupby(["capture", "Label"]):
        b = tr[(tr["capture"] == cap) & ~y]
        if len(g) >= 100:
            camp.append((lab, pd.concat([g.sample(min(3000, len(g)), random_state=0),
                                         b.sample(10_000, random_state=0)])))
    rows = []
    for c in feats:
        v = tr[c].replace([np.inf, -np.inf], np.nan)
        top = v.value_counts(normalize=True, dropna=False).iloc[0]
        filled = s[c].replace([np.inf, -np.inf], np.nan).fillna(v.median())
        auc = roc_auc_score(ys, filled) if v.nunique() > 1 else .5
        # eta^2 of the feature's ranks over benign captures: how well it identifies the day
        r = filled[~ys].rank()
        g = r.groupby(ben["capture"])
        eta = (g.size() * (g.mean() - r.mean()) ** 2).sum() / max(((r - r.mean()) ** 2).sum(), 1e-9)
        best, who = .5, ""
        if v.nunique() > 1:
            for lab, d in camp:
                a = roc_auc_score(d["Label"] != "BENIGN",
                                  d[c].replace([np.inf, -np.inf], np.nan).fillna(v.median()))
                if max(a, 1 - a) > best:
                    best, who = max(a, 1 - a), lab
        rows.append(dict(max_campaign_auc=best, campaign=who, feature=c, top_value_share=top, n_unique=v.nunique(),
                         single_auc=max(auc, 1 - auc), benign_capture_eta2=eta))
    return pd.DataFrame(rows), y.mean()


def main(cache, out):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(cache / "raw_audit.json", out / "raw_audit.json")
    files = sorted(p for p in cache.glob("*.parquet") if "hours" in p.name.lower())
    assert len(files) == 8, files
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    log = {"rows_loaded": len(df)}
    feats = [c for c in df.columns if c not in META]

    # --- exact duplicates (all features + label), keep the first occurrence in time
    dup = pd.util.hash_pandas_object(df[feats + ["Label"]], index=False).duplicated()
    log["dup_feature_label"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    df["split"], minutes = assign_splits(df)
    df["tkey"] = tuple_key(df)
    df["skey"] = session_key(df, df["tkey"])
    minutes.to_csv(out / "minute_groups.csv", index=False)

    # --- column decisions, made on Train only
    tr = df[df["split"] == "train"]
    audit, _ = feature_audit(tr, feats)
    reason = {}
    for r in audit.itertuples():
        if r.n_unique <= 1:
            reason[r.feature] = "constant on Train"
        elif r.top_value_share > .999:
            reason[r.feature] = "near-constant on Train (>99.9% one value)"
        elif r.feature in FINGERPRINT:
            reason[r.feature] = "host TCP-stack fingerprint (leakage-prone)"
    alive = [c for c in feats if c not in reason]
    rk = tr[alive].replace([np.inf, -np.inf], np.nan).sample(200_000, random_state=0)
    corr = rk.corr(method="spearman").abs()
    for i, a in enumerate(alive):
        for b in alive[:i]:
            if b not in reason and corr.loc[a, b] > .999:
                reason[a] = f"redundant with {b} (|rho|>0.999)"
                break
    keep = [c for c in feats if c not in reason]
    audit["decision"] = ["dropped" if f in reason else "retained" for f in audit["feature"]]
    audit["reason"] = [reason.get(f, "flow behaviour, no identifier") for f in audit["feature"]]

    # --- after dropping columns new exact duplicates appear: remove them as well
    dup2 = pd.util.hash_pandas_object(df[keep + ["Label"]], index=False).duplicated()
    log["dup_after_column_drop"] = int(dup2.sum())
    df = df[~dup2].reset_index(drop=True)

    # --- purge session keys that would cross a boundary
    sets = {}
    log["purged"] = {}
    seen = set()
    for s in ["train", "val", "test"]:
        part = df[df["split"] == s]
        bad = part["skey"].isin(seen)
        log["purged"][s] = int(bad.sum())
        log.setdefault("purged_attacks", {})[s] = int((bad & (part["Label"] != "BENIGN")).sum())
        df = df.drop(index=part.index[bad])
        sets[s] = set(part.loc[~bad, "skey"])
        seen |= sets[s]
    sets["shift"] = set(df.loc[df["split"] == "shift", "skey"])
    df = df.reset_index(drop=True)
    minute_key = df["capture"] + df["ts"].dt.strftime("%d%H%M")
    mk = {s: set(minute_key[df["split"] == s]) for s in SPLITS}
    xh = pd.util.hash_pandas_object(df[keep], index=False)
    xk = {s: set(xh[df["split"] == s]) for s in SPLITS}
    pairs = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]]
    log["overlap"] = {f"{a}|{b}": {"session_keys": len(sets[a] & sets[b]),
                                   "capture_minutes": len(mk[a] & mk[b]),
                                   "feature_vectors": len(xk[a] & xk[b])} for a, b in pairs}
    assert all(v["session_keys"] == 0 and v["capture_minutes"] == 0 for v in log["overlap"].values())
    tk = {s: set(df.loc[df["split"] == s, "tkey"]) for s in SPLITS}
    log["recycled_5tuples"] = {f"{a}|{b}": len(tk[a] & tk[b]) for a, b in pairs}
    log["unique_keys"] = {s: {"sessions": len(sets[s]), "minutes": len(mk[s])} for s in SPLITS}

    # --- preprocessing fitted strictly on Train
    X = df[keep].replace([np.inf, -np.inf], np.nan).to_numpy("float64")
    m = {s: (df["split"] == s).to_numpy() for s in SPLITS}
    log["imputed_cells"] = {s: int(np.isnan(X[m[s]]).sum()) for s in SPLITS}
    pre = make_preprocessor().fit(X[m["train"]])
    joblib.dump(pre, cache / "preprocessor.joblib")
    np.savez(cache / "splits.npz", features=np.array(keep),
             **{f"F_{s}": df.loc[m[s], FINGERPRINT].to_numpy("float32") for s in SPLITS},
             **{f"X_{s}": np.clip(pre.transform(X[m[s]]), -10, 10).astype("float32") for s in SPLITS},
             **{f"R_{s}": X[m[s]].astype("float32") for s in SPLITS if s != "train"},
             **{f"y_{s}": (df["Label"][m[s]] != "BENIGN").to_numpy("int8") for s in SPLITS})
    df[META + ["split"]].to_parquet(cache / "meta.parquet", index=False)

    ct = pd.crosstab(df["Label"], df["split"])[SPLITS]
    ct.to_csv(out / "class_by_split.csv")
    audit.to_csv(out / "feature_audit.csv", index=False)
    log["n_features"] = len(keep)
    log["sizes"] = {s: int(m[s].sum()) for s in SPLITS}
    log["attack_rate"] = {s: float((df["Label"][m[s]] != "BENIGN").mean()) for s in SPLITS}
    (out / "split_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1)); print(ct)
    pd.set_option("display.width", 200, "display.max_rows", 100, "display.max_colwidth", 70)
    print(audit.round(3).to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
