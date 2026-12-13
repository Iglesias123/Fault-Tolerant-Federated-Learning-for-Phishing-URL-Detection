"""Lexical feature extraction from a URL string. Pure function, no network access (so there is no
SSRF surface): features that need the page, WHOIS or a search engine are returned as None."""
import ipaddress
import re
from urllib.parse import urlsplit

SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly", "adf.ly", "bit.do", "cutt.ly",
    "rebrand.ly", "shorturl.at", "tiny.cc", "lnkd.in", "rb.gy", "s.id", "v.gd", "t.ly", "qr.net", "x.co",
}
# second-level public suffixes that should count as one label, e.g. example.co.id
SLD = {"co", "com", "net", "org", "gov", "edu", "ac", "or", "go", "sch", "web", "my"}


class BadUrl(ValueError):
    pass


def normalise(raw):
    raw = raw.strip()
    if not raw or len(raw) > 2048 or any(c in raw for c in " \t\r\n"):
        raise BadUrl("Enter a single URL without spaces (max 2048 characters).")
    given = "://" in raw
    if not given:
        raw = "http://" + raw
    parts = urlsplit(raw)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BadUrl("Only http:// and https:// URLs with a host name are supported.")
    return raw, parts, given


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    return bool(re.fullmatch(r"0x[0-9a-f]+", host, re.I) or re.fullmatch(r"\d{8,10}", host))


def extract(raw):
    url, p, scheme_given = normalise(raw)
    host = (p.hostname or "").lower()
    try:
        port = p.port
    except ValueError:
        raise BadUrl("The port number in the URL is not valid.")
    f = {}
    f["having_IP_Address"] = -1 if _is_ip(host) else 1
    n = len(url)
    f["URL_Length"] = 1 if n < 54 else (0 if n <= 75 else -1)
    f["Shortining_Service"] = -1 if host.removeprefix("www.") in SHORTENERS else 1
    f["having_At_Symbol"] = -1 if "@" in url else 1
    f["double_slash_redirecting"] = -1 if url.rfind("//") > 7 else 1
    f["Prefix_Suffix"] = -1 if "-" in host else 1
    labels = host.removeprefix("www.").split(".")
    dots = len(labels) - 1
    if len(labels) >= 3 and labels[-2] in SLD and len(labels[-1]) == 2:
        dots -= 1  # country-code second-level suffix such as co.id
    f["having_Sub_Domain"] = 1 if dots <= 1 else (0 if dots == 2 else -1)
    f["HTTPS_token"] = -1 if "https" in host else 1
    f["port"] = -1 if port not in (None, 80, 443) else 1
    # http:// can never be a valid certificate; for https the certificate must be inspected -> unknown
    # (no scheme typed -> we do not know either)
    f["SSLfinal_State"] = -1 if (p.scheme == "http" and scheme_given) else None
    return {"url": url, "host": host, "scheme": p.scheme if scheme_given else None, "features": f}
