"""Step 0: download all raw datasets into data/raw/ (about 200 MB).

Never open these links in a browser: they are real phishing URLs. We only read them as text.
"""
import urllib.request
import zipfile
from pathlib import Path

RAW = Path("data/raw")
HF = "https://huggingface.co/datasets"
FILES = {
    "phiusiil.zip": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    "mitake.csv": f"{HF}/Mitake/PhishingURLsANDBenignURLs/resolve/main/PhishBenignDataset.csv",
    "hannousse_train.parquet": f"{HF}/pirocheto/phishing-url/resolve/main/data/train.parquet",
    "hannousse_test.parquet": f"{HF}/pirocheto/phishing-url/resolve/main/data/test.parquet",
    "phishunt_feed.csv": "https://phishunt.io/feed.csv",
    "openphish_feed.txt": "https://openphish.com/feed.txt",
    "pdb_active_links.txt": "https://raw.githubusercontent.com/Phishing-Database/Phishing.Database/master/phishing-links-ACTIVE.txt",
    "tranco.zip": "https://tranco-list.eu/top-1m.csv.zip",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        print("downloading", name)
        urllib.request.urlretrieve(url, RAW / name)
    with zipfile.ZipFile(RAW / "phiusiil.zip") as z:
        z.extractall(RAW)


if __name__ == "__main__":
    main()
