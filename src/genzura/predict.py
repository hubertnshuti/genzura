"""Use the trained model: python -m genzura.predict "https://bk-rwanda-verify.com/login"

Layers (same as real security products):
  1. Allowlist: official sites people trust (bk.rw, irembo.gov.rw, ...) and Rwandan
     government/academic domains, which only verified institutions can register.
  2. ML model for everything else -> risk score 0-100 + plain-language reasons.
"""
import sys
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .features import BRANDS, extract_features, registered_domain, FEATURE_NAMES
from .normalize import normalize_url

MODEL_PATH = "models/genzura_model.joblib"
ALLOWLIST = {d for ds in BRANDS.values() for d in ds} | {
    "google.com", "youtube.com", "whatsapp.com", "facebook.com", "x.com", "twitter.com",
    "instagram.com", "linkedin.com", "wikipedia.org", "github.com", "microsoft.com",
}
TRUSTED_SUFFIXES = (".gov.rw", ".ac.rw", ".mil.rw")

REASONS = {
    "brand_mismatch": "uses a brand name (bank, MTN, Irembo...) but is not that brand's real website",
    "brand_typosquat": "website name is a misspelling of a well-known brand",
    "suspicious_tld": "uses a domain ending often abused by scammers (.xyz, .top, .online...)",
    "n_suspicious_words": "contains bait words like 'login', 'verify', 'claim', 'bonus'",
    "has_ip": "uses a raw IP address instead of a website name",
    "free_hosting": "hosted on a free website builder often abused for scams",
    "n_hyphens_host": "website name has many dashes (e.g. bk-rwanda-verify)",
    "n_subdomains": "has many sub-parts in the address to hide the real website",
    "is_punycode": "uses look-alike characters from other alphabets",
    "text_score": "letter patterns in the link resemble known scam links",
    "url_len": "unusually long link",
    "host_entropy": "website name looks random or machine-generated",
    "n_digits_host": "website name contains many numbers",
    "risky_extension": "points directly to a file that can install software",
    "has_at": "contains '@', a trick that hides the real destination",
}


@lru_cache(maxsize=1)
def load_model(path=MODEL_PATH):
    return joblib.load(path)


def check_url(url: str, use_allowlist: bool = True) -> dict:
    norm = normalize_url(url)
    dom = registered_domain(norm)
    host = norm.split("/")[0]
    if use_allowlist and (dom in ALLOWLIST or host.endswith(TRUSTED_SUFFIXES)):
        return {"url": url, "risk_score": 0, "verdict": "SAFE", "reasons": ["official / verified website"]}

    model = load_model()
    df = pd.DataFrame([dict(zip(FEATURE_NAMES, extract_features(norm)), url=norm)])
    X = model.stack(df)
    p = float(model.booster.predict_proba(X)[0, 1])
    t = model.thresholds
    verdict = "DANGEROUS" if p >= t["dangerous"] else "SUSPICIOUS" if p >= t["suspicious"] else "SAFE"

    # Which features pushed THIS link toward 'malicious' (SHAP values computed by LightGBM).
    contrib = model.booster.booster_.predict(X, pred_contrib=True)[0][:-1]
    order = np.argsort(-contrib)
    reasons = [REASONS[model.feature_names[i]] for i in order
               if contrib[i] > 0.15 and model.feature_names[i] in REASONS][:3]
    return {"url": url, "risk_score": round(100 * p), "verdict": verdict, "reasons": reasons}


if __name__ == "__main__":
    for u in sys.argv[1:]:
        print(check_url(u))
