from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

import pandas as pd


URL_NUMERIC_FEATURES = [
    "domain_length",
    "is_domain_ip",
    "tld_length",
    "subdomain_count",
    "has_obfuscation",
    "obfuscation_ratio",
    "letter_ratio",
    "digit_ratio",
    "is_https",
    "suspicious_token_count",
]
URL_CATEGORICAL_FEATURES = ["tld"]
SUSPICIOUS_TOKENS = (
    "login", "verify", "account", "secure", "update", "password", "wallet", "signin"
)


def extract_url_features(value: str) -> dict[str, object]:
    raw = value.strip()
    candidate = raw if "://" in raw else f"//{raw}"
    parsed = urlsplit(candidate)
    host = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise ValueError("Enter a complete HTTP or HTTPS URL with a hostname.")
    labels = [part for part in host.split(".") if part]
    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0
    tld = labels[-1] if len(labels) > 1 else ""
    letters = sum(char.isalpha() for char in raw)
    digits = sum(char.isdigit() for char in raw)
    obfuscated = sum(char == "%" for char in raw)
    lowered = raw.lower()
    return {
        "url_length": len(raw),
        "domain_length": len(host),
        "is_domain_ip": is_ip,
        "tld_length": len(tld),
        "subdomain_count": max(0, len(labels) - 2),
        "has_obfuscation": int(obfuscated > 0),
        "obfuscated_char_count": obfuscated,
        "obfuscation_ratio": obfuscated / max(1, len(raw)),
        "letter_ratio": letters / max(1, len(raw)),
        "digit_ratio": digits / max(1, len(raw)),
        "is_https": int(parsed.scheme.lower() == "https"),
        "suspicious_token_count": sum(token in lowered for token in SUSPICIOUS_TOKENS),
        "tld": tld or "unknown",
    }


def url_feature_frame(urls: list[str]) -> pd.DataFrame:
    return pd.DataFrame([extract_url_features(url) for url in urls])
