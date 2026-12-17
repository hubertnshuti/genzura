"""URL normalization.

Different datasets write URLs differently (some keep "https://", some drop it,
some keep "www."). If we left those differences in, the model could learn
"which dataset did this URL come from?" instead of "is this URL phishing?".
So every URL goes through the same normalization before anything else.
"""
import re

_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_HOST_END = re.compile(r"[/?#]")


def normalize_url(url: str) -> str:
    """Return a canonical form: no scheme, lowercase host, no leading 'www.', no trailing '/'."""
    u = str(url).strip().strip("\"'")
    u = _SCHEME.sub("", u)
    m = _HOST_END.search(u)
    host, rest = (u[: m.start()], u[m.start():]) if m else (u, "")
    host = host.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    out = (host + rest).rstrip("/")
    return out


def split_url(norm: str):
    """Split a normalized URL into (host, path, query)."""
    m = _HOST_END.search(norm)
    if not m:
        return norm, "", ""
    host, rest = norm[: m.start()], norm[m.start():]
    rest = rest.split("#", 1)[0]
    path, _, query = rest.partition("?")
    return host, path, query
