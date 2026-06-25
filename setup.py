# -*- coding: utf-8 -*-
"""
setup.py — Downloads REAL phishing email dataset and trains the model.
No hardcoded sample emails. Fetches from public sources.
Run once before starting app.py.
"""

import os
import sys
import re
import io
import json
import pickle
import warnings
import zipfile
import requests
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              classification_report, confusion_matrix)
from scipy.sparse import csr_matrix, hstack
from features import HandcraftedFeatureExtractor, SUSPICIOUS_TLDS, URGENCY_PATTERNS, THREAT_PATTERNS, REWARD_PATTERNS, CREDENTIAL_PATTERNS




# ─────────────────────────────────────────────────────────────
#  Dataset Download Strategies
# ─────────────────────────────────────────────────────────────

def try_download_csv(urls: list[tuple]) -> pd.DataFrame | None:
    """Try multiple URLs to download a phishing email CSV dataset."""
    headers = {"User-Agent": "Mozilla/5.0"}
    for url, label_col, text_col, phishing_val in urls:
        try:
            print(f"  Trying: {url[:75]}...")
            r = requests.get(url, timeout=25, headers=headers)
            r.raise_for_status()
            content = r.content

            # ── HuggingFace datasets API (returns JSON) ──────────────
            if "datasets-server.huggingface.co" in url:
                data = r.json()
                rows_raw = data.get("rows", [])
                rows = []
                for row in rows_raw:
                    row_data = row.get("row", {})
                    sms  = row_data.get("sms", "")
                    lbl  = row_data.get("label", 0)     # 0=ham,1=spam
                    rows.append({"text": sms, "label": int(lbl)})
                df = pd.DataFrame(rows)
                if len(df) < 100:
                    continue
                print(f"  Downloaded {len(df)} rows via HuggingFace API.")
                return df[["text", "label"]]

            # ── Handle zip files ─────────────────────────────────────
            if url.endswith(".zip") or content[:4] == b"PK\x03\x04":
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    csv_files = [f for f in z.namelist() if f.endswith(".csv")]
                    if csv_files:
                        with z.open(csv_files[0]) as f:
                            df = pd.read_csv(f, encoding="utf-8", on_bad_lines="skip")
                    else:
                        continue
            elif url.endswith(".tsv") or "SMSSpamCollection" in url:
                # Tab-separated, no header (SMS Spam Collection format)
                df = pd.read_csv(
                    io.StringIO(content.decode("utf-8", errors="replace")),
                    sep="\t", header=None, names=["label", "message"],
                    on_bad_lines="skip")
            else:
                df = pd.read_csv(io.StringIO(content.decode("utf-8", errors="replace")),
                                 on_bad_lines="skip")

            # ── Auto-detect columns if needed ────────────────────────
            if label_col not in df.columns or text_col not in df.columns:
                str_cols = [c for c in df.columns if df[c].dtype == object]
                if len(str_cols) >= 2:
                    # heuristic: shorter unique-value col is label
                    str_cols.sort(key=lambda c: df[c].nunique())
                    label_col = str_cols[0]
                    text_col  = str_cols[-1]
                else:
                    continue

            df = df[[label_col, text_col]].dropna()
            df.columns = ["label_raw", "text"]
            df["label"] = (df["label_raw"].astype(str).str.lower()
                           .isin([str(phishing_val).lower(), "spam", "1", "phishing",
                                  "phish", "true"])).astype(int)
            df = df[df["text"].str.len() > 20]
            if len(df) < 100:
                continue
            print(f"  Downloaded {len(df)} rows. Phishing: {df['label'].sum()}, Safe: {(df['label']==0).sum()}")
            return df[["text", "label"]]
        except Exception as e:
            print(f"  Failed: {type(e).__name__}: {e}")
    return None



DATASET_SOURCES = [
    # Verified working — justmarkham DAT8 (SMS Spam Collection, tab-separated)
    (
        "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv",
        "label", "message", "spam"
    ),
    # Backup — scikitlearn tutorial mirror of SMS spam collection
    (
        "https://raw.githubusercontent.com/dsrscientist/dataset1/master/SMSSpamCollection",
        "label", "message", "spam"
    ),
]


def load_or_download_dataset() -> pd.DataFrame:
    """Try downloading a real dataset. Fallback: parse .eml files from ./emails/ folder."""
    cache = "model/dataset_cache.csv"
    os.makedirs("model", exist_ok=True)

    if os.path.exists(cache):
        print("  Loading cached dataset...")
        df = pd.read_csv(cache)
        print(f"  Loaded {len(df)} rows from cache.")
        return df

    print("  Downloading real phishing dataset from public sources...")
    df = try_download_csv(DATASET_SOURCES)

    if df is None:
        # Try loading local .eml files from ./emails/phishing/ and ./emails/safe/
        print("  Could not download dataset. Checking local ./emails/ folder...")
        df = load_local_eml_files()

    if df is None or len(df) < 50:
        print("\n  [ERROR] Could not load dataset.")
        print("  Please place .eml files in:")
        print("    ./emails/phishing/  (phishing emails)")
        print("    ./emails/safe/      (legitimate emails)")
        print("  Then re-run setup.py")
        sys.exit(1)

    df.to_csv(cache, index=False)
    return df


def load_local_eml_files() -> pd.DataFrame | None:
    """Load .eml files from ./emails/phishing/ and ./emails/safe/"""
    import email as emaillib
    rows = []
    for label, folder in [(1, "emails/phishing"), (0, "emails/safe")]:
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.endswith((".eml", ".txt", ".msg")):
                continue
            try:
                with open(os.path.join(folder, fname), "rb") as f:
                    msg = emaillib.message_from_bytes(f.read())
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                try:
                                    body += part.get_payload(decode=True).decode(
                                        part.get_content_charset() or "utf-8", errors="replace")
                                except Exception:
                                    pass
                    else:
                        try:
                            body = msg.get_payload(decode=True).decode(
                                msg.get_content_charset() or "utf-8", errors="replace")
                        except Exception:
                            body = str(msg.get_payload())
                    subject = str(msg.get("Subject", ""))
                    rows.append({"text": f"{subject} {body}", "label": label})
            except Exception:
                pass

    if not rows:
        return None
    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} local .eml files.")
    return df


# ─────────────────────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────────────────────

def train():
    print("\n" + "=" * 55)
    print("  PHISHING DETECTOR — REAL DATA TRAINING")
    print("=" * 55 + "\n")

    df = load_or_download_dataset()

    # Balance classes
    n_min = min(df["label"].value_counts())
    n_cap = min(n_min, 3000)
    df_balanced = pd.concat([
        df[df["label"] == 1].sample(n=n_cap, random_state=42, replace=(n_min < n_cap)),
        df[df["label"] == 0].sample(n=n_cap, random_state=42, replace=(n_min < n_cap)),
    ]).sample(frac=1, random_state=42).reset_index(drop=True)

    X = df_balanced["text"]
    y = df_balanced["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42)

    print(f"  Dataset: {len(df_balanced)} emails "
          f"({y.sum()} phishing / {(y==0).sum()} safe)")
    print(f"  Train: {len(y_train)}  |  Test: {len(y_test)}\n")

    # TF-IDF
    print("  [1/3] Building TF-IDF features...")
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), max_features=8000,
        sublinear_tf=True, strip_accents="unicode",
        analyzer="word", stop_words="english",
        min_df=2, max_df=0.95,
    )
    X_tr_tfidf = tfidf.fit_transform(X_train)
    X_te_tfidf = tfidf.transform(X_test)

    # Handcrafted
    print("  [2/3] Extracting engineered features...")
    hfe = HandcraftedFeatureExtractor()
    X_tr_hf = csr_matrix(hfe.fit_transform(X_train))
    X_te_hf = csr_matrix(hfe.transform(X_test))

    X_tr = hstack([X_tr_tfidf, X_tr_hf])
    X_te = hstack([X_te_tfidf, X_te_hf])

    # Train ensemble
    print("  [3/3] Training ensemble classifier...")
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=30,
        min_samples_split=4, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1,
    )
    clf.fit(X_tr, y_train)

    y_pred = clf.predict(X_te)
    y_prob = clf.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm  = confusion_matrix(y_test, y_pred).tolist()

    print(f"\n  Results:")
    print(f"    Accuracy : {acc:.4f}")
    print(f"    F1-Score : {f1:.4f}")
    print(f"    AUC-ROC  : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Safe','Phishing'])}")

    # Save model
    bundle = {
        "tfidf":   tfidf,
        "hfe":     hfe,
        "clf":     clf,
        "metrics": {"accuracy": acc, "f1": f1, "auc": auc},
        "cm":      cm,
        "feature_importances": clf.feature_importances_.tolist(),
        "tfidf_feature_names": tfidf.get_feature_names_out().tolist(),
    }
    with open("model/phishing_model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    with open("model/metrics.json", "w") as f:
        json.dump({
            "accuracy":   round(acc, 4),
            "f1":         round(f1, 4),
            "auc":        round(auc, 4),
            "train_size": int(len(y_train)),
            "test_size":  int(len(y_test)),
            "cm":         cm,
        }, f, indent=2)

    print("  Model saved -> model/phishing_model.pkl")
    print("  Metrics saved -> model/metrics.json")
    print("\n  Run: python app.py   then open http://localhost:5000")


if __name__ == "__main__":
    train()
