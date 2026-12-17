"""Hand-made (lexical) features computed from the URL text only.

The model never opens the web page: it is faster, safer (we never touch a
scam server) and keeps user data private. Every feature below can be read
directly from the characters of the link.
"""
import math
import re
from collections import Counter

import numpy as np
import tldextract
from Levenshtein import distance as lev

from .normalize import split_url

# Offline public-suffix list (bundled snapshot) -> no network calls at runtime.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

# Brands people are tricked with, mapped to their real registered domains.
BRANDS = {
    # Rwanda
    "bankofkigali": ["bk.rw"], "bk": ["bk.rw"], "irembo": ["irembo.gov.rw"], "mtn": ["mtn.co.rw", "mtn.com"],
    "momo": ["mtn.co.rw"], "airtel": ["airtel.co.rw", "airtel.com", "airtel.in"],
    "equity": ["equitybank.co.rw", "equitybankgroup.com"], "bpr": ["bpr.rw"],
    "rra": ["rra.gov.rw"], "rssb": ["rssb.rw"], "bnr": ["bnr.rw"], "kcb": ["kcbgroup.com"],
    "ecobank": ["ecobank.com"], "rdb": ["rdb.rw"], "nida": ["nida.gov.rw"],
    # Global
    "paypal": ["paypal.com"], "apple": ["apple.com", "icloud.com"], "icloud": ["icloud.com"],
    "microsoft": ["microsoft.com", "live.com", "office.com"], "office365": ["office.com"],
    "outlook": ["outlook.com", "live.com"], "google": ["google.com"], "gmail": ["google.com"],
    "facebook": ["facebook.com"], "instagram": ["instagram.com"], "whatsapp": ["whatsapp.com"],
    "amazon": ["amazon.com"], "netflix": ["netflix.com"], "binance": ["binance.com"],
    "coinbase": ["coinbase.com"], "metamask": ["metamask.io"], "dhl": ["dhl.com"],
    "fedex": ["fedex.com"], "usps": ["usps.com"], "wellsfargo": ["wellsfargo.com"],
    "chase": ["chase.com"], "linkedin": ["linkedin.com"], "telegram": ["telegram.org"],
    "steam": ["steampowered.com", "steamcommunity.com"], "adobe": ["adobe.com"],
    "dropbox": ["dropbox.com"], "docusign": ["docusign.com", "docusign.net"],
}
BRAND_LABELS = {b: [d.split(".")[0] for d in ds] for b, ds in BRANDS.items()}

SUSPICIOUS_WORDS = {
    "login", "log-in", "signin", "sign-in", "verify", "verification", "secure", "security",
    "account", "update", "confirm", "password", "passwd", "banking", "wallet", "billing",
    "support", "unlock", "suspend", "suspended", "webscr", "recover", "claim", "bonus",
    "reward", "prize", "free", "gift", "kyc", "otp", "pin", "auth", "validate", "invoice",
}
SUSPICIOUS_TLDS = {
    "xyz", "top", "icu", "site", "online", "live", "click", "buzz", "tk", "ml", "ga", "cf", "gq",
    "work", "rest", "shop", "cyou", "sbs", "lol", "monster", "vip", "support", "info", "cc", "su",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly",
    "rb.gy", "shorturl.at", "tiny.cc", "s.id", "rebrand.ly", "t.ly",
}
FREE_HOSTS = (
    "000webhostapp.com", "firebaseapp.com", "web.app", "vercel.app", "netlify.app",
    "github.io", "weebly.com", "wixsite.com", "blogspot.com", "pages.dev", "workers.dev",
    "glitch.me", "ngrok.io", "ngrok-free.app", "herokuapp.com", "ipfs", "webflow.io",
    "square.site", "godaddysites.com", "sharepoint.com", "repl.co", "duckdns.org",
)
RISKY_EXT = re.compile(r"\.(exe|apk|scr|zip|rar|msi|bat|js|jar|vbs)$")
IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "n_subdomains", "n_dots_host",
    "n_hyphens_host", "n_hyphens", "n_digits", "digit_ratio", "n_digits_host", "n_special",
    "has_at", "has_ip", "has_port", "n_path_segments", "n_query_params", "has_double_slash",
    "host_entropy", "url_entropy", "longest_token", "tld_len", "suspicious_tld", "is_punycode",
    "n_suspicious_words", "brand_mismatch", "brand_typosquat", "is_shortener", "free_hosting",
    "risky_extension", "has_percent_encoding", "upper_ratio_path", "vowel_ratio_domain",
    "is_gov_or_edu",
]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def extract_features(norm: str) -> list:
    """Compute the feature vector for ONE normalized URL (see FEATURE_NAMES)."""
    host, path, query = split_url(norm)
    hostname = host.split("@")[-1].split(":")[0]
    ext = _EXTRACT(hostname)
    domain, suffix, sub = ext.domain, ext.suffix, ext.subdomain
    registered = f"{domain}.{suffix}" if suffix else domain
    low = norm.lower()
    tokens = [t for t in TOKEN_SPLIT.split(low) if t]
    tokset = set(tokens)

    # Brand checks: brand name appears, but the real (registered) domain is not the brand's.
    brand_mismatch = 0
    for b, official in BRANDS.items():
        hit = b in tokset or (len(b) >= 5 and any(t.startswith(b) for t in tokens))
        if hit and registered not in official:
            brand_mismatch = 1
            break
    # Typosquatting: registered label is 1-2 edits away from a brand label (but not equal).
    typo = 0
    if len(domain) >= 4:
        for labels in BRAND_LABELS.values():
            for lab in labels:
                if len(lab) >= 4 and domain != lab and lev(domain, lab) <= (1 if len(lab) < 7 else 2):
                    typo = 1
                    break
            if typo:
                break

    digits = sum(ch.isdigit() for ch in norm)
    letters_dom = [c for c in domain if c.isalpha()]
    return [
        len(norm), len(host), len(path), len(query),
        len([s for s in sub.split(".") if s]) if sub else 0,
        hostname.count("."), hostname.count("-"), norm.count("-"),
        digits, digits / max(len(norm), 1), sum(ch.isdigit() for ch in hostname),
        sum(norm.count(c) for c in "@~%=&_+!$*,;"),
        int("@" in host), int(bool(IPV4.match(hostname))), int(":" in host.split("@")[-1]),
        len([p for p in path.split("/") if p]), len([q for q in query.split("&") if q]),
        int("//" in path),
        _entropy(hostname), _entropy(norm), max((len(t) for t in tokens), default=0),
        len(suffix), int(suffix.split(".")[-1] in SUSPICIOUS_TLDS), int("xn--" in hostname),
        sum(1 for t in tokens if t in SUSPICIOUS_WORDS), brand_mismatch, typo,
        int(registered in SHORTENERS), int(any(f in hostname for f in FREE_HOSTS)),
        int(bool(RISKY_EXT.search(path))), int("%" in norm),
        sum(c.isupper() for c in path) / max(len(path), 1),
        sum(c in "aeiou" for c in letters_dom) / max(len(letters_dom), 1),
        int(any(x in suffix.split(".") for x in ("gov", "edu", "ac", "mil"))),
    ]


def featurize(urls) -> np.ndarray:
    """Feature matrix for a list of normalized URLs."""
    return np.asarray([extract_features(u) for u in urls], dtype=np.float32)


def registered_domain(norm: str) -> str:
    """e.g. 'login.bk-verify.com/x' -> 'bk-verify.com'. Used to group splits by website."""
    host = split_url(norm)[0].split("@")[-1].split(":")[0]
    ext = _EXTRACT(host)
    return f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
