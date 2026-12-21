"""Step 1: read the eight raw CIC-IDS2017 CSVs, count raw defects, cache as parquet.

Usage: python src/load.py <csv_dir> <cache_dir>
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP",
           "Destination Port", "Protocol", "Timestamp"]


def parse_time(s: pd.Series) -> pd.Series:
    """Day-first timestamps on a 12-hour clock without AM/PM.

    Captures ran 09:00-17:00, so hours 1-7 are afternoon hours.
    """
    t = pd.to_datetime(s.str.strip(), dayfirst=True, format="mixed")
    return t + pd.to_timedelta(np.where(t.dt.hour < 8, 12, 0), unit="h")


def load_one(args):
    path, cache = Path(args[0]), Path(args[1])
    df = pd.read_csv(path, encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    raw_rows = len(df)
    df = df.dropna(how="all")
    blank = raw_rows - len(df)
    # the dash in "Web Attack - X" is a non-ASCII byte in the source files
    df["Label"] = (df["Label"].str.strip()
                   .str.replace(r"[^\x00-\x7F]+", "-", regex=True))
    feats = [c for c in df.columns if c not in ID_COLS + ["Label"]]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype("float64")
    x = df[feats].to_numpy()
    info = {
        "file": path.name, "raw_rows": raw_rows, "blank_rows": blank,
        "rows": len(df), "cols": df.shape[1],
        "nan": {c: int(v) for c, v in zip(feats, np.isnan(x).sum(0)) if v},
        "posinf": {c: int(v) for c, v in zip(feats, np.isposinf(x).sum(0)) if v},
        "neginf": {c: int(v) for c, v in zip(feats, np.isneginf(x).sum(0)) if v},
        "negative": {c: int(v) for c, v in zip(feats, (x < 0).sum(0)) if v},
        "labels": df["Label"].value_counts().to_dict(),
    }
    df["ts"] = parse_time(df["Timestamp"])
    info["t_min"], info["t_max"] = str(df["ts"].min()), str(df["ts"].max())
    df["capture"] = path.name.split(".pcap")[0]
    for c in ["Source Port", "Destination Port", "Protocol"]:
        df[c] = df[c].astype("int32")
    df.drop(columns="Timestamp").to_parquet(cache / f"{df['capture'].iloc[0]}.parquet", index=False)
    return info


if __name__ == "__main__":
    src, cache = Path(sys.argv[1]), Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.csv"), key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(5) as ex:
        infos = list(ex.map(load_one, [(f, cache) for f in files]))
    (cache / "raw_audit.json").write_text(json.dumps(infos, indent=1))
    for i in infos:
        print(i["file"][:45], i["raw_rows"], i["blank_rows"], i["rows"], i["cols"],
              i["t_min"], i["t_max"], "nan", i["nan"], "inf", i["posinf"], "-inf", i["neginf"])
        print("   ", i["labels"])
