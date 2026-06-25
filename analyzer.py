# -*- coding: utf-8 -*-
"""
analyzer.py — Core email analysis engine.
No pre-written identifications. Learns from real data.
Extracts deep features from raw email headers + body.
"""

import re
import sys
import email
import email.policy
import email.header
import urllib.parse
import hashlib
from datetime import datetime

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ── URL/Domain analysis ─────────────────────────────────────

SUSPICIOUS_TLDS = {
    ".tk", ".ml", ".gq", ".cf", ".xyz", ".top", ".club",
    ".work", ".loan", ".bid", ".win", ".racing", ".download",
    ".stream", ".review", ".trade", ".date", ".faith",
    ".accountant", ".science", ".party", ".gdn",
}

FREE_EMAIL_PROVIDERS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "aol.com", "protonmail.com", "icloud.com", "mail.com",
}

URGENCY_PATTERNS = [
    r"\b(urgent|immediately|asap|right now|act now|hurry|expires?)\b",
    r"\b(24\s*hours?|48\s*hours?|within\s*\d+\s*(hour|day|minute)s?)\b",
    r"\b(last\s+chance|final\s+notice|deadline|limited\s+time)\b",
]

THREAT_PATTERNS = [
    r"\b(suspend|terminat|deactivat|block|lock|restrict|close)\w*\b",
    r"\b(hack|breach|compromise|unauthorized|suspicious|unusual)\w*\b",
    r"\b(virus|malware|trojan|ransomware|infected)\b",
]

REWARD_PATTERNS = [
    r"\b(win|won|winner|prize|reward|gift|free|bonus|cashback)\b",
    r"\b(congratulations?|selected|chosen|lucky|eligible)\b",
    r"\$\s*[\d,]+(?:\.\d{2})?",
    r"\b(refund|claim|redeem|collect|award)\b",
]

CREDENTIAL_PATTERNS = [
    r"\b(password|passwd|username|login|credential)\b",
    r"\b(ssn|social\s+security|date\s+of\s+birth|dob)\b",
    r"\b(credit\s+card|card\s+number|cvv|expiry|bank\s+account|routing)\b",
    r"\b(pin|otp|one.time|verification\s+code|security\s+code)\b",
]


def extract_urls(text: str) -> list[dict]:
    """Find all URLs and assess each one."""
    raw_urls = re.findall(r"https?://[^\s<>\"']+", text)
    results = []
    for url in raw_urls:
        url = url.rstrip(".,;)")
        try:
            parsed = urllib.parse.urlparse(url)
            domain = parsed.netloc.lower()
            path   = parsed.path.lower()
            tld    = "." + domain.split(".")[-1] if "." in domain else ""

            flags = []
            if tld in SUSPICIOUS_TLDS:
                flags.append("suspicious_tld")
            if re.search(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", domain):
                flags.append("ip_address_url")
            if domain.count(".") > 3:
                flags.append("subdomain_heavy")
            if len(url) > 75:
                flags.append("long_url")
            if any(kw in domain for kw in ["secure","verify","login","account","update","confirm","bank","paypal","microsoft","apple","amazon","netflix","ebay"]):
                flags.append("brand_spoofing")
            if "@" in url:
                flags.append("at_sign_in_url")
            if "//" in path:
                flags.append("double_slash_path")
            if re.search(r"(\w+)-(\w+)-(\w+)", domain):
                flags.append("hyphenated_domain")

            risk = min(len(flags) * 25, 100)
            results.append({
                "url": url[:120],
                "domain": domain,
                "tld": tld,
                "flags": flags,
                "risk": risk,
            })
        except Exception:
            pass
    return results


def decode_header_value(value: str) -> str:
    if not value:
        return ""
    try:
        parts = email.header.decode_header(value)
        out = []
        for part, charset in parts:
            if isinstance(part, bytes):
                out.append(part.decode(charset or "utf-8", errors="replace"))
            else:
                out.append(str(part))
        return " ".join(out)
    except Exception:
        return str(value)


def analyze_headers(msg) -> dict:
    """Detect header anomalies that indicate spoofing or phishing."""
    issues = []

    from_raw     = decode_header_value(msg.get("From", ""))
    reply_to_raw = decode_header_value(msg.get("Reply-To", ""))
    return_path  = decode_header_value(msg.get("Return-Path", ""))
    x_mailer     = decode_header_value(msg.get("X-Mailer", ""))
    subject      = decode_header_value(msg.get("Subject", ""))

    from_email   = re.search(r"[\w.+-]+@[\w.-]+\.\w+", from_raw)
    reply_email  = re.search(r"[\w.+-]+@[\w.-]+\.\w+", reply_to_raw)

    if from_email and reply_email:
        from_domain  = from_email.group().split("@")[1].lower()
        reply_domain = reply_email.group().split("@")[1].lower()
        if from_domain != reply_domain:
            issues.append(f"reply-to mismatch (from: {from_domain}, reply-to: {reply_domain})")

    if from_email and return_path:
        ret_match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", return_path)
        if ret_match:
            from_d = from_email.group().split("@")[1].lower()
            ret_d  = ret_match.group().split("@")[1].lower()
            if from_d != ret_d:
                issues.append("return-path domain mismatch")

    if from_email:
        from_d = from_email.group().split("@")[1].lower()
        tld = "." + from_d.split(".")[-1]
        if tld in SUSPICIOUS_TLDS:
            issues.append(f"sender uses suspicious TLD: {tld}")

    received_list = msg.get_all("Received", [])
    if len(received_list) > 6:
        issues.append(f"excessive hops ({len(received_list)} received headers)")

    if not msg.get("DKIM-Signature") and not msg.get("DomainKey-Signature"):
        issues.append("no DKIM signature")

    if not msg.get("Authentication-Results"):
        issues.append("no authentication results header")

    if subject and re.search(r"re:\s*re:\s*re:", subject, re.IGNORECASE):
        issues.append("suspicious reply chain in subject")

    if subject and len(re.findall(r"[A-Z]", subject)) / max(len(subject), 1) > 0.5:
        issues.append("excessive caps in subject")

    return {
        "from":         from_raw,
        "reply_to":     reply_to_raw,
        "return_path":  return_path,
        "subject":      subject,
        "x_mailer":     x_mailer,
        "issues":       issues,
        "has_dkim":     bool(msg.get("DKIM-Signature")),
        "hop_count":    len(received_list),
    }


def count_pattern_hits(text: str, patterns: list) -> list:
    hits = []
    for pat in patterns:
        found = re.findall(pat, text, re.IGNORECASE)
        hits.extend([f.strip() if isinstance(f, str) else f[0].strip() for f in found])
    return list(set(hits))[:10]


def extract_body(msg) -> str:
    """Extract plain text body from email message object."""
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            if ct == "text/plain":
                try:
                    body += part.get_payload(decode=True).decode(
                        part.get_content_charset() or "utf-8", errors="replace")
                except Exception:
                    pass
            elif ct == "text/html" and not body:
                try:
                    raw = part.get_payload(decode=True).decode(
                        part.get_content_charset() or "utf-8", errors="replace")
                    body += re.sub(r"<[^>]+>", " ", raw)
                except Exception:
                    pass
    else:
        try:
            body = msg.get_payload(decode=True).decode(
                msg.get_content_charset() or "utf-8", errors="replace")
            if msg.get_content_type() == "text/html":
                body = re.sub(r"<[^>]+>", " ", body)
        except Exception:
            body = str(msg.get_payload())
    return body.strip()


def analyze_email(raw_email_text: str, model_bundle: dict) -> dict:
    """
    Full analysis of a raw email string.
    Returns a detailed result dict for the UI.
    """
    try:
        msg = email.message_from_string(raw_email_text, policy=email.policy.compat32)
    except Exception:
        msg = email.message_from_string(raw_email_text)

    header_info = analyze_headers(msg)
    body        = extract_body(msg)
    subject     = header_info["subject"] or decode_header_value(msg.get("Subject", ""))
    full_text   = f"{subject} {body}"

    urls             = extract_urls(full_text)
    urgency_hits     = count_pattern_hits(full_text, URGENCY_PATTERNS)
    threat_hits      = count_pattern_hits(full_text, THREAT_PATTERNS)
    reward_hits      = count_pattern_hits(full_text, REWARD_PATTERNS)
    credential_hits  = count_pattern_hits(full_text, CREDENTIAL_PATTERNS)

    # ML prediction
    ml_score = 0.0
    ml_label = "unknown"
    if model_bundle:
        try:
            from scipy.sparse import csr_matrix, hstack as sp_hstack
            tfidf = model_bundle["tfidf"]
            hfe   = model_bundle["hfe"]
            clf   = model_bundle["clf"]
            X_tf  = tfidf.transform([full_text])
            X_hf  = csr_matrix(hfe.transform([full_text]))
            X     = sp_hstack([X_tf, X_hf])
            prob  = clf.predict_proba(X)[0]
            ml_score = float(prob[1])
            ml_label = "phishing" if ml_score >= 0.5 else "safe"
        except Exception as e:
            ml_score = 0.5
            ml_label = "unknown"

    # Heuristic score
    heuristic_factors = []
    h_score = 0.0

    suspicious_urls = [u for u in urls if u["risk"] >= 50]
    if suspicious_urls:
        h_score += min(len(suspicious_urls) * 0.15, 0.40)
        heuristic_factors.append(f"{len(suspicious_urls)} suspicious URL(s)")

    if header_info["issues"]:
        h_score += min(len(header_info["issues"]) * 0.08, 0.30)
        heuristic_factors.extend(header_info["issues"][:3])

    if urgency_hits:
        h_score += 0.10
        heuristic_factors.append(f"urgency language: {', '.join(urgency_hits[:3])}")
    if credential_hits:
        h_score += 0.20
        heuristic_factors.append(f"credential request: {', '.join(credential_hits[:3])}")
    if threat_hits:
        h_score += 0.10
        heuristic_factors.append(f"threat language: {', '.join(threat_hits[:3])}")
    if reward_hits:
        h_score += 0.08
        heuristic_factors.append(f"reward bait: {', '.join(reward_hits[:3])}")

    h_score = min(h_score, 1.0)

    # Combined score: weighted blend
    if ml_label != "unknown":
        final_score = 0.65 * ml_score + 0.35 * h_score
    else:
        final_score = h_score

    if final_score >= 0.70:
        verdict    = "PHISHING"
        risk_level = "HIGH"
        color      = "#ef4444"
    elif final_score >= 0.45:
        verdict    = "SUSPICIOUS"
        risk_level = "MEDIUM"
        color      = "#f59e0b"
    else:
        verdict    = "SAFE"
        risk_level = "LOW"
        color      = "#22c55e"

    return {
        "id":              hashlib.md5(raw_email_text[:200].encode()).hexdigest()[:8],
        "timestamp":       datetime.now().isoformat(),
        "verdict":         verdict,
        "risk_level":      risk_level,
        "color":           color,
        "final_score":     round(final_score * 100, 1),
        "ml_score":        round(ml_score * 100, 1),
        "heuristic_score": round(h_score * 100, 1),
        "subject":         subject or "(no subject)",
        "from":            header_info["from"] or "(unknown sender)",
        "urls":            urls,
        "header_issues":   header_info["issues"],
        "header_info": {
            "has_dkim":   header_info["has_dkim"],
            "hop_count":  header_info["hop_count"],
            "reply_to":   header_info["reply_to"],
        },
        "indicators": {
            "urgency":     urgency_hits,
            "threats":     threat_hits,
            "rewards":     reward_hits,
            "credentials": credential_hits,
        },
        "heuristic_factors": heuristic_factors,
        "body_preview":  body[:300].replace("\n", " ").strip() if body else "",
    }
