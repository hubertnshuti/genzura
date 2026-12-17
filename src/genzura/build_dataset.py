"""Step 1: build clean datasets from the raw downloads.

Label convention used everywhere in this project: 1 = malicious (phishing), 0 = safe.

Outputs (data/processed/):
  train_pool.parquet  - PhiUSIIL + Mixed-886K, normalized, deduplicated  (used for training/validation/test)
  ext_hannousse.parquet - Hannousse 2021 dataset (different source, never trained on)
  ext_fresh.parquet   - live phishing links collected Dec 2026 + top legitimate sites
  ext_rwanda.parquet  - hand-made Rwanda test set
"""
import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, featurize, registered_domain
from .normalize import normalize_url

RAW = Path("data/raw")
OUT = Path("data/processed")
SEED = 42
log = {}


def _clean(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Normalize, drop empty rows, drop exact duplicates, drop URLs that appear with both labels."""
    n0 = len(df)
    df = df.dropna(subset=["url"]).copy()
    df["url"] = df["url"].map(normalize_url)
    df = df[df["url"].str.len() > 3]
    conflicts = df.groupby("url")["label"].nunique()
    bad = set(conflicts[conflicts > 1].index)
    df = df[~df["url"].isin(bad)].drop_duplicates("url")
    log[name] = {"raw_rows": n0, "conflicting_urls_removed": len(bad), "final_rows": len(df),
                 "malicious": int(df.label.sum()), "safe": int((df.label == 0).sum())}
    print(name, log[name], flush=True)
    return df


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    urls = df["url"].tolist()
    chunks = [urls[i:i + 20000] for i in range(0, len(urls), 20000)]
    with Pool(2) as p:
        X = np.vstack(p.map(featurize, chunks))
        doms = sum(p.map(_domains, chunks), [])
    out = df.reset_index(drop=True)
    out["domain"] = doms
    out[FEATURE_NAMES] = X
    return out


def _domains(urls):
    return [registered_domain(u) for u in urls]


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # PhiUSIIL: label 1 = legitimate in the original file -> flip it.
    phi = pd.read_csv(RAW / "PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
    phi = pd.DataFrame({"url": phi.URL, "label": 1 - phi.label, "source": "PhiUSIIL"})
    # Mixed-886K (Hugging Face Mitake/PhishingURLsANDBenignURLs): label 1 = malicious already.
    mix = pd.read_csv(RAW / "mitake.csv")
    mix = pd.DataFrame({"url": mix.url, "label": mix.label, "source": "Mixed886K"})
    pool = _clean(pd.concat([phi, mix]), "train_pool")
    pool = _add_features(pool)
    pool.to_parquet(OUT / "train_pool.parquet")
    seen = set(pool.url)

    # External 1: Hannousse et al. 2021 (both classes, collected independently).
    han = pd.concat([pd.read_parquet(RAW / f"hannousse_{s}.parquet") for s in ("train", "test")])
    han = pd.DataFrame({"url": han.url, "label": (han.status == "phishing").astype(int), "source": "Hannousse2021"})
    han = _clean(han, "ext_hannousse")
    log["ext_hannousse"]["overlap_with_training_removed"] = int(han.url.isin(seen).sum())
    _add_features(han[~han.url.isin(seen)]).to_parquet(OUT / "ext_hannousse.parquet")

    # External 2: fresh links (downloaded 17 Dec 2026).
    hunt = pd.read_csv(RAW / "phishunt_feed.csv", usecols=["url"])
    opf = pd.read_csv(RAW / "openphish_feed.txt", header=None, names=["url"])
    pdb = pd.read_csv(RAW / "pdb_active_links.txt", header=None, names=["url"], on_bad_lines="skip")
    pdb = pdb[pdb.url.str.startswith("http")].sample(4000, random_state=SEED)
    with zipfile.ZipFile(RAW / "tranco.zip") as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=["rank", "dom"])
    tr = tr[tr["rank"] <= 100000].sample(5000, random_state=SEED)
    fresh = pd.concat([
        pd.DataFrame({"url": pd.concat([hunt.url, opf.url, pdb.url]), "label": 1, "source": "PhishFeeds-Dec2026"}),
        pd.DataFrame({"url": "https://" + tr.dom, "label": 0, "source": "Tranco-top100k"}),
    ])
    fresh = _clean(fresh, "ext_fresh")
    log["ext_fresh"]["overlap_with_training_removed"] = int(fresh.url.isin(seen).sum())
    _add_features(fresh[~fresh.url.isin(seen)]).to_parquet(OUT / "ext_fresh.parquet")

    # External 3: Rwanda.
    rw = pd.read_csv("data/rwanda_test_set.csv")
    rw["source"] = "Rwanda"
    rw = _clean(rw[["url", "label", "source", "note"]], "ext_rwanda")
    _add_features(rw).to_parquet(OUT / "ext_rwanda.parquet")

    Path("reports").mkdir(exist_ok=True)
    json.dump(log, open("reports/data_summary.json", "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
