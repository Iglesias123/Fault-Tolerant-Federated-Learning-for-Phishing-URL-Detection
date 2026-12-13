"""Human-readable description of the 30 UCI features and which values each one can take.

group: "url"  = can be computed from the URL text alone (this service does it)
       "page" = needs the page's HTML / certificate / WHOIS / search-engine data (the user supplies it)
Values: 1 = legitimate-looking, 0 = suspicious, -1 = phishing-looking (UCI encoding).
"""

def _o(*pairs):
    return [{"value": v, "label": l} for v, l in pairs]

YES_NO = lambda bad, good: _o((-1, bad), (1, good))

CATALOG = [
    ("having_IP_Address", "url", "Host is an IP address", YES_NO("Yes, IP address", "No, domain name")),
    ("URL_Length", "url", "URL length", _o((1, "Under 54 characters"), (0, "54 to 75 characters"), (-1, "Over 75 characters"))),
    ("Shortining_Service", "url", "URL shortening service", YES_NO("Shortener used", "Not a shortener")),
    ("having_At_Symbol", "url", "'@' in the URL", YES_NO("Contains @", "No @")),
    ("double_slash_redirecting", "url", "'//' after the protocol", YES_NO("Extra // present", "Normal")),
    ("Prefix_Suffix", "url", "Hyphen in the domain", YES_NO("Hyphen in domain", "No hyphen")),
    ("having_Sub_Domain", "url", "Number of sub-domains", _o((1, "None"), (0, "One"), (-1, "Two or more"))),
    ("SSLfinal_State", "page", "HTTPS and certificate quality", _o((1, "HTTPS, trusted issuer, 1 year or older"), (0, "HTTPS, untrusted issuer"), (-1, "No HTTPS / invalid"))),
    ("Domain_registeration_length", "page", "Domain registration length", _o((1, "Registered for more than 1 year"), (-1, "Expires within 1 year"))),
    ("Favicon", "page", "Favicon source", YES_NO("Loaded from another domain", "Same domain")),
    ("port", "url", "Non-standard port", YES_NO("Unusual port", "Standard port")),
    ("HTTPS_token", "url", "'https' token inside the domain part", YES_NO("Fake https token in host", "No")),
    ("Request_URL", "page", "Share of page objects loaded from other domains", YES_NO("22% or more external", "Under 22% external")),
    ("URL_of_Anchor", "page", "Share of anchors pointing elsewhere / empty", _o((1, "Under 31%"), (0, "31% to 67%"), (-1, "Over 67%"))),
    ("Links_in_tags", "page", "Links in meta/script/link tags to other domains", _o((1, "Under 17%"), (0, "17% to 81%"), (-1, "Over 81%"))),
    ("SFH", "page", "Server form handler", _o((1, "Posts to same domain"), (0, "Posts to another domain"), (-1, "Empty or about:blank"))),
    ("Submitting_to_email", "page", "Form submits to e-mail", YES_NO("mailto: / mail()", "No")),
    ("Abnormal_URL", "page", "Host missing from WHOIS identity", YES_NO("Mismatch", "Matches")),
    ("Redirect", "page", "Redirects (encoded 0/1 in the dataset)", _o((1, "Many redirects"), (0, "Few redirects"))),
    ("on_mouseover", "page", "onMouseOver changes the status bar", YES_NO("Yes", "No")),
    ("RightClick", "page", "Right click disabled", YES_NO("Disabled", "Enabled")),
    ("popUpWidnow", "page", "Pop-up window with text fields", YES_NO("Yes", "No")),
    ("Iframe", "page", "Invisible iframe", YES_NO("Yes", "No")),
    ("age_of_domain", "page", "Domain age", _o((1, "6 months or older"), (-1, "Younger than 6 months"))),
    ("DNSRecord", "page", "DNS record exists", YES_NO("No record", "Record found")),
    ("web_traffic", "page", "Web traffic rank", _o((1, "Top 100,000"), (0, "Below top 100,000"), (-1, "No data"))),
    ("Page_Rank", "page", "PageRank", YES_NO("Low (under 0.2)", "0.2 or higher")),
    ("Google_Index", "page", "Indexed by Google", YES_NO("Not indexed", "Indexed")),
    ("Links_pointing_to_page", "page", "Links pointing to the page", _o((1, "More than 2"), (0, "1 or 2"), (-1, "None"))),
    ("Statistical_report", "page", "Host in public phishing statistics", YES_NO("Listed", "Not listed")),
]


def as_json():
    return [{"name": n, "group": g, "label": l, "options": o} for n, g, l, o in CATALOG]


NAMES = [c[0] for c in CATALOG]
