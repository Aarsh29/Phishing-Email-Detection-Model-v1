# -*- coding: utf-8 -*-
"""
features.py — Shared feature extractor used by both setup.py and app.py.
Must be importable so the pickled model can be unpickled in app.py.
"""

import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".gq", ".cf", ".xyz", ".top", ".club", ".work",
    ".loan", ".bid", ".win", ".racing", ".download", ".stream",
    ".review", ".trade", ".date", ".faith", ".accountant",
}

URGENCY_PATTERNS = [
    r"\b(urgent|immediately|asap|right now|act now|hurry)\b",
    r"\b(24\s*hours?|48\s*hours?|within\s*\d+\s*(hour|day)s?)\b",
    r"\b(last\s+chance|final\s+notice|deadline|limited\s+time)\b",
]
THREAT_PATTERNS = [
    r"\b(suspend|terminat|deactivat|block|lock|restrict|close)\w*\b",
    r"\b(hack|breach|compromis|unauthorized|suspicious|unusual)\w*\b",
]
REWARD_PATTERNS = [
    r"\b(win|won|winner|prize|reward|gift|free|bonus)\b",
    r"\b(congratulations?|selected|chosen|lucky|eligible)\b",
    r"\$\s*[\d,]+(?:\.\d{2})?",
]
CREDENTIAL_PATTERNS = [
    r"\b(password|username|login|credential)\b",
    r"\b(ssn|social\s+security|date\s+of\s+birth|dob)\b",
    r"\b(credit\s+card|card\s+number|cvv|bank\s+account|routing)\b",
]


class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts numerical hand-crafted features from email/message text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            text = text if isinstance(text, str) else ""
            low  = text.lower()
            urls = re.findall(r"https?://\S+", text)

            def pat_count(patterns):
                return sum(bool(re.search(p, low)) for p in patterns)

            rows.append([
                # URL features
                len(urls),
                int(any(any(t in u.lower() for t in SUSPICIOUS_TLDS) for u in urls)),
                int(bool(re.search(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}", text))),
                sum(1 for u in urls if len(u) > 75),
                # Pattern features
                pat_count(URGENCY_PATTERNS),
                pat_count(THREAT_PATTERNS),
                pat_count(REWARD_PATTERNS),
                pat_count(CREDENTIAL_PATTERNS),
                # Text statistics
                text.count("!"),
                text.count("?"),
                text.count("$"),
                len([c for c in text if c.isupper()]) / max(len(text), 1),
                len(re.findall(r"\b[A-Z]{3,}\b", text)),
                np.mean([len(w) for w in text.split()]) if text.split() else 0,
                len(text),
                # Header-like features
                int("reply-to" in low),
                int("no-reply" in low or "noreply" in low),
                int("verify" in low or "confirm" in low),
                int("click here" in low or "click below" in low),
                int(bool(re.search(r"\b(24|48)\s*hour", low))),
            ])
        return np.array(rows)
