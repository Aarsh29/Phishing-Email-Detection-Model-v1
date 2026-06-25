# -*- coding: utf-8 -*-
"""
========================================================
  Phishing Email Detection Model — Scikit-learn
========================================================
  Features:
    - Synthetic dataset of phishing & legitimate emails
    - Feature engineering (URLs, keywords, text stats)
    - TF-IDF + custom features pipeline
    - Random Forest classifier (with hyperparameter tuning)
    - Accuracy, Confusion Matrix, Classification Report
    - Save / Load model for inference
========================================================
"""

import re
import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend – no display required
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import seaborn as sns

# Fix Windows terminal encoding to support Unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
from sklearn.preprocessing import StandardScaler, label_binarize
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
#  1.  DATASET GENERATION
# ─────────────────────────────────────────────────────────────

PHISHING_SUBJECTS = [
    "URGENT: Your account has been compromised!",
    "Action Required: Verify your PayPal account now",
    "Your bank account is suspended — click here",
    "FREE iPhone 15 Pro — claim your prize!",
    "You have won a $1000 Amazon gift card",
    "Important: Login attempt from unknown device",
    "ALERT: Unusual sign-in detected — verify immediately",
    "Your password will expire in 24 hours",
    "Confirm your identity to avoid account suspension",
    "Final notice: Update billing information",
    "Your Netflix subscription is about to expire",
    "IRS Tax Refund: Claim your $2,300 refund now",
    "Security Alert: Your Apple ID was used in unknown location",
    "Congratulations! You've been selected as a winner",
    "Immediate action required: Verify email address",
]

PHISHING_BODIES = [
    "Dear Customer, We detected unusual activity. Click http://malicious-login.tk/verify to secure your account. Failure to act within 24 hours will result in suspension. Enter your credentials: username, password, SSN.",
    "Hello, Your PayPal account has been limited. Visit http://paypal-secure.xyz/login to restore access. Provide your full name, DOB and credit card number to verify.",
    "IMPORTANT NOTICE: Your bank account (Chase) shows suspicious transactions. Click http://chase-verify.ml/secure now. We need your account number and PIN to protect your funds.",
    "Congratulations! You have been randomly selected to receive a FREE iPhone 15 Pro. Click http://prize-claim.gq/iphone to claim. Limited time offer! Act NOW!",
    "You have WON $1000 Amazon Gift Card! Click http://amazon-gift.cf/claim to redeem. Please verify by entering your credit card info for identity confirmation.",
    "Security Alert! We noticed login from Russia. If this wasn't you, IMMEDIATELY click http://microsoft-support.tk/verify and change password. Urgent action required!",
    "Your password expires in 24 hours. To continue using our service, update now at http://password-reset.gq/update. Enter current and new password. Failure = account locked.",
    "FINAL NOTICE from IRS: You are owed $2,300 refund. Fill form at http://irs-refund.ml/claim. Provide SSN, bank routing and account number to receive direct deposit.",
    "Apple ID Alert: Used in Miami, FL. If not you, click http://apple-id.tk/verify NOW! Your data and purchases may be at risk. Enter Apple ID and password to secure.",
    "Netflix billing failed. Update payment method at http://netflix-billing.gq/update within 24hrs to avoid suspension. Enter card number, expiry and CVV code immediately.",
]

SAFE_SUBJECTS = [
    "Meeting agenda for Monday — Q2 Review",
    "Your order #38291 has shipped",
    "Newsletter: Top 10 Python tips this week",
    "Invitation: Team lunch on Friday",
    "Re: Project deadline discussion",
    "Your monthly bank statement is ready",
    "Welcome to our community forum!",
    "Reminder: Annual performance review",
    "Receipt for your recent purchase",
    "New comment on your article",
    "Your flight booking confirmation",
    "Happy Birthday from the team!",
    "Update: New features in version 3.2",
    "Weekly digest: Industry news",
    "Thanks for subscribing to our newsletter",
]

SAFE_BODIES = [
    "Hi team, please find attached the agenda for our Monday Q2 review meeting at 10 AM in Conference Room B. We will cover sales performance, marketing metrics, and product roadmap. Best regards, Sarah",
    "Good news! Your order #38291 for 'Wireless Headphones' has shipped via FedEx. Tracking number: 794644792798. Expected delivery: June 28. Visit fedex.com to track your package.",
    "This week in Python: We cover list comprehensions, decorators, and async programming. Read more at our blog: blog.pythontips.com. Unsubscribe at any time. Happy coding!",
    "Hi everyone, You are invited to the team lunch on Friday at Noon at Bella Italia restaurant, 123 Main St. Please RSVP by Wednesday. Looking forward to seeing you all! — John",
    "Following up on our discussion about the project deadline. I believe we can extend to July 15 given the scope changes. Please review the updated timeline in the attached document.",
    "Your bank statement for June 2024 is now available in your online banking portal. Log in at chase.com to view transactions and download your PDF statement. Questions? Call 1-800-935-9935.",
    "Welcome to TechForum! Your account has been created successfully. Username: john_doe. Explore topics at forum.techforum.com. Our community guidelines are linked in your profile.",
    "Reminder: Your annual performance review is scheduled for July 5 at 2 PM with your manager. Please complete the self-assessment form by June 30. HR Team",
    "Thank you for your purchase! Receipt #INV-20240623. Items: Python for Everybody ($29.99). Total: $29.99. Questions? Contact support@bookstore.com. Your satisfaction is guaranteed.",
    "Alex left a comment on your article 'Getting Started with Machine Learning': 'Great introduction! Very clear explanations.' View and reply at medium.com/notifications.",
]

def generate_dataset(n_phishing: int = 500, n_safe: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced synthetic email dataset."""
    rng = np.random.default_rng(seed)

    def expand(templates: list, n: int) -> list:
        out = []
        for i in range(n):
            base = templates[i % len(templates)]
            noise = f" ref-{rng.integers(1000, 9999)}"
            out.append(base + noise)
        return out

    subj_ph = expand(PHISHING_SUBJECTS, n_phishing)
    body_ph = expand(PHISHING_BODIES,   n_phishing)
    subj_sf = expand(SAFE_SUBJECTS,     n_safe)
    body_sf = expand(SAFE_BODIES,       n_safe)

    df = pd.DataFrame({
        "subject": subj_ph + subj_sf,
        "body":    body_ph + body_sf,
        "label":   [1] * n_phishing + [0] * n_safe,     # 1=Phishing, 0=Safe
    })
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
#  2.  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

PHISHING_KEYWORDS = [
    "urgent", "verify", "suspend", "account", "click here", "limited time",
    "winner", "prize", "free", "login", "password", "update", "confirm",
    "bank", "credit card", "ssn", "social security", "act now", "immediately",
    "expire", "compromised", "alert", "security", "unusual activity",
    "refund", "congratulations", "selected", "claim", "credentials",
]

SUSPICIOUS_TLDS = [".tk", ".ml", ".gq", ".cf", ".xyz", ".top", ".club", ".work", ".loan"]


def extract_url_count(text: str) -> int:
    return len(re.findall(r"http[s]?://\S+", text))

def extract_suspicious_url(text: str) -> int:
    urls = re.findall(r"http[s]?://\S+", text)
    return int(any(any(tld in u.lower() for tld in SUSPICIOUS_TLDS) for u in urls))

def extract_ip_in_url(text: str) -> int:
    return int(bool(re.search(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text)))

def extract_keyword_count(text: str) -> int:
    low = text.lower()
    return sum(kw in low for kw in PHISHING_KEYWORDS)

def extract_exclamation_count(text: str) -> int:
    return text.count("!")

def extract_caps_ratio(text: str) -> float:
    if not text:
        return 0.0
    alpha = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in alpha) / max(len(alpha), 1)

def extract_digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(c.isdigit() for c in text) / max(len(text), 1)

def extract_avg_word_length(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return np.mean([len(w) for w in words])

def extract_has_sensitive_words(text: str) -> int:
    sensitive = ["ssn", "social security", "credit card", "routing number",
                 "account number", "pin", "password", "username", "dob"]
    low = text.lower()
    return int(any(s in low for s in sensitive))


class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts numerical hand-crafted features from email text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            combined = text if isinstance(text, str) else ""
            rows.append([
                extract_url_count(combined),
                extract_suspicious_url(combined),
                extract_ip_in_url(combined),
                extract_keyword_count(combined),
                extract_exclamation_count(combined),
                extract_caps_ratio(combined),
                extract_digit_ratio(combined),
                extract_avg_word_length(combined),
                extract_has_sensitive_words(combined),
                len(combined),                         # email length
                combined.count("?"),                   # question marks
                combined.count("$"),                   # dollar signs
            ])
        return np.array(rows)


# ─────────────────────────────────────────────────────────────
#  3.  COMBINED PIPELINE
# ─────────────────────────────────────────────────────────────

class CombinedTextTransformer(BaseEstimator, TransformerMixin):
    """Joins subject + body into one text string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [f"{row['subject']} {row['body']}" for _, row in X.iterrows()]


def build_pipeline():
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        stop_words="english",
    )
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return tfidf, clf


# ─────────────────────────────────────────────────────────────
#  4.  VISUALISATION HELPERS
# ─────────────────────────────────────────────────────────────

PALETTE = {
    "bg":        "#0f1117",
    "surface":   "#1a1d2e",
    "accent1":   "#7c3aed",   # purple
    "accent2":   "#06b6d4",   # cyan
    "danger":    "#ef4444",
    "safe":      "#22c55e",
    "text":      "#e2e8f0",
    "muted":     "#64748b",
}

def style_fig(fig, title: str = ""):
    fig.patch.set_facecolor(PALETTE["bg"])
    if title:
        fig.suptitle(title, color=PALETTE["text"], fontsize=14, fontweight="bold", y=1.02)

def style_ax(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    ax.set_facecolor(PALETTE["surface"])
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["muted"])
    ax.tick_params(colors=PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    if title:
        ax.set_title(title, color=PALETTE["text"], fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=8)


def plot_confusion_matrix(cm: np.ndarray, labels: list, save_path: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    style_fig(fig)
    style_ax(ax, title="Confusion Matrix", xlabel="Predicted Label", ylabel="True Label")

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Purples",
        xticklabels=labels, yticklabels=labels,
        linewidths=2, linecolor=PALETTE["bg"],
        ax=ax, cbar=True,
        annot_kws={"size": 16, "weight": "bold", "color": PALETTE["text"]},
    )
    ax.tick_params(colors=PALETTE["text"], labelsize=11)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=PALETTE["text"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Confusion matrix saved → {save_path}")


def plot_roc_curve(y_test, y_prob, save_path: str):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    style_fig(fig)
    style_ax(ax, title=f"ROC Curve  (AUC = {auc:.4f})", xlabel="False Positive Rate", ylabel="True Positive Rate")

    ax.plot(fpr, tpr, color=PALETTE["accent1"], lw=2.5, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["muted"], lw=1.5, label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE["accent1"])
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["muted"],
              labelcolor=PALETTE["text"], fontsize=11)
    ax.grid(True, alpha=0.15, color=PALETTE["muted"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ ROC curve saved → {save_path}")


def plot_feature_importance(feature_names: list, importances: np.ndarray, save_path: str, top_n: int = 20):
    idx = np.argsort(importances)[-top_n:][::-1]
    top_names  = [feature_names[i] for i in idx]
    top_scores = importances[idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    style_fig(fig)
    style_ax(ax, title=f"Top {top_n} Feature Importances", xlabel="Importance Score", ylabel="Feature")

    colors = [PALETTE["accent1"] if i < 5 else PALETTE["accent2"] for i in range(top_n)]
    bars = ax.barh(range(top_n), top_scores[::-1], color=colors[::-1], edgecolor="none", height=0.7)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_names[::-1], fontsize=9, color=PALETTE["text"])
    ax.grid(axis="x", alpha=0.15, color=PALETTE["muted"])

    for bar, score in zip(bars, top_scores[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{score:.4f}", va="center", ha="left", fontsize=8, color=PALETTE["muted"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Feature importance chart saved → {save_path}")


def plot_pr_curve(y_test, y_prob, save_path: str):
    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 6))
    style_fig(fig)
    style_ax(ax, title="Precision–Recall Curve", xlabel="Recall", ylabel="Precision")

    ax.plot(recall, precision, color=PALETTE["accent2"], lw=2.5)
    ax.fill_between(recall, precision, alpha=0.12, color=PALETTE["accent2"])
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.15, color=PALETTE["muted"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Precision-Recall curve saved → {save_path}")


def plot_model_comparison(results: dict, save_path: str):
    models  = list(results.keys())
    metrics = ["Accuracy", "F1-Score", "AUC-ROC"]
    data    = np.array([[results[m][k] for k in metrics] for m in models])

    x      = np.arange(len(models))
    width  = 0.25
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["safe"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    style_fig(fig)
    style_ax(ax, title="Model Comparison", xlabel="Model", ylabel="Score")

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, data[:, i], width, label=metric, color=color,
                      edgecolor="none", alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=8, color=PALETTE["text"])

    ax.set_xticks(x + width)
    ax.set_xticklabels(models, color=PALETTE["text"])
    ax.set_ylim([0, 1.12])
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["muted"],
              labelcolor=PALETTE["text"])
    ax.grid(axis="y", alpha=0.15, color=PALETTE["muted"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✔ Model comparison chart saved → {save_path}")


# ─────────────────────────────────────────────────────────────
#  5.  MAIN TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "═" * 60)
    print("  PHISHING EMAIL DETECTION — TRAINING PIPELINE")
    print("═" * 60)

    # ── Prepare text ──────────────────────────────────────────
    combined_text = df["subject"] + " " + df["body"]
    y = df["label"].values

    X_text_train, X_text_test, y_train, y_test = train_test_split(
        combined_text, y, test_size=0.2, random_state=42, stratify=y
    )
    X_df_train = df.loc[X_text_train.index, ["subject", "body"]]
    X_df_test  = df.loc[X_text_test.index,  ["subject", "body"]]

    print(f"\n  Dataset: {len(df)} emails  ({y.sum()} phishing / {(y==0).sum()} safe)")
    print(f"  Train: {len(y_train)}  |  Test: {len(y_test)}")

    # ── TF-IDF features ───────────────────────────────────────
    print("\n  [1/4] Extracting TF-IDF features …")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                            sublinear_tf=True, strip_accents="unicode",
                            analyzer="word", stop_words="english")
    X_tfidf_train = tfidf.fit_transform(X_text_train)
    X_tfidf_test  = tfidf.transform(X_text_test)

    # ── Hand-crafted features ─────────────────────────────────
    print("  [2/4] Extracting hand-crafted features …")
    hfe = HandcraftedFeatureExtractor()
    X_hf_train = csr_matrix(hfe.fit_transform(X_text_train))
    X_hf_test  = csr_matrix(hfe.transform(X_text_test))

    # ── Combine ───────────────────────────────────────────────
    X_train_full = hstack([X_tfidf_train, X_hf_train])
    X_test_full  = hstack([X_tfidf_test,  X_hf_test])

    # ── Train multiple models ─────────────────────────────────
    print("  [3/4] Training classifiers …")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=20, class_weight="balanced",
            random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42),
        "Logistic Regression": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=42),
    }

    results    = {}
    best_model = None
    best_auc   = 0.0

    for name, model in models.items():
        model.fit(X_train_full, y_train)
        y_pred = model.predict(X_test_full)
        y_prob = model.predict_proba(X_test_full)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        results[name] = {"Accuracy": acc, "F1-Score": f1, "AUC-ROC": auc}

        if auc > best_auc:
            best_auc   = auc
            best_model = (name, model, y_pred, y_prob)

        print(f"    • {name:<22}  Acc={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}")

    best_name, best_clf, y_pred, y_prob = best_model

    # ── Detailed report ───────────────────────────────────────
    print("\n  [4/4] Generating reports & charts …")
    print("\n" + "─" * 60)
    print(f"  BEST MODEL: {best_name}")
    print("─" * 60)
    print(f"\n  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"  AUC-ROC   : {roc_auc_score(y_test, y_prob):.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    # ── Cross-validation ──────────────────────────────────────
    cv_scores = cross_val_score(best_clf, X_train_full, y_train, cv=5, scoring="accuracy")
    print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Save plots ────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, ["Safe", "Phishing"], os.path.join(output_dir, "confusion_matrix.png"))
    plot_roc_curve(y_test, y_prob, os.path.join(output_dir, "roc_curve.png"))
    plot_pr_curve(y_test, y_prob, os.path.join(output_dir, "pr_curve.png"))
    plot_model_comparison(results, os.path.join(output_dir, "model_comparison.png"))

    if hasattr(best_clf, "feature_importances_"):
        feature_names = (tfidf.get_feature_names_out().tolist() +
                         ["url_count", "suspicious_url", "ip_in_url",
                          "keyword_count", "exclamations", "caps_ratio",
                          "digit_ratio", "avg_word_len", "sensitive_words",
                          "email_length", "question_marks", "dollar_signs"])
        importances = best_clf.feature_importances_
        plot_feature_importance(
            feature_names, importances,
            os.path.join(output_dir, "feature_importance.png"))

    # ── Persist model ─────────────────────────────────────────
    model_path = os.path.join(output_dir, "phishing_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"tfidf": tfidf, "hfe": hfe, "clf": best_clf,
                     "model_name": best_name}, f)
    print(f"  ✔ Model saved → {model_path}")

    return best_clf, tfidf, hfe, results


# ─────────────────────────────────────────────────────────────
#  6.  INFERENCE DEMO
# ─────────────────────────────────────────────────────────────

def load_model(model_dir: str):
    path = os.path.join(model_dir, "phishing_model.pkl")
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["tfidf"], bundle["hfe"], bundle["clf"]


def predict_email(subject: str, body: str, tfidf, hfe, clf) -> dict:
    text = subject + " " + body
    X_tfidf = tfidf.transform([text])
    X_hf    = csr_matrix(hfe.transform([text]))
    X       = hstack([X_tfidf, X_hf])

    label = clf.predict(X)[0]
    prob  = clf.predict_proba(X)[0]
    return {
        "prediction":   "🚨 PHISHING" if label == 1 else "✅ SAFE",
        "label":        label,
        "phishing_prob": prob[1],
        "safe_prob":     prob[0],
    }


def run_demo(tfidf, hfe, clf):
    test_emails = [
        {
            "subject": "URGENT: Your PayPal account has been suspended!",
            "body": "Dear user, We detected suspicious activity. Click http://paypal-secure.tk/verify NOW to restore access. Enter your password and credit card number.",
        },
        {
            "subject": "Team lunch on Thursday",
            "body": "Hi everyone, just a reminder that we have a team lunch at noon. See you at the usual place! Best, Mike",
        },
        {
            "subject": "You have WON a FREE iPhone!",
            "body": "Congratulations! You are our lucky winner. Claim your FREE iPhone 15 at http://prize-winner.gq/claim. Limited time offer — act NOW!",
        },
        {
            "subject": "Your monthly statement is ready",
            "body": "Your bank statement for June 2024 is available. Log in at chase.com to view transactions. Contact 1-800-935-9935 for questions.",
        },
    ]

    print("\n" + "═" * 60)
    print("  INFERENCE DEMO — Sample Emails")
    print("═" * 60)

    for i, email in enumerate(test_emails, 1):
        result = predict_email(email["subject"], email["body"], tfidf, hfe, clf)
        print(f"\n  Email #{i}")
        print(f"  Subject : {email['subject'][:60]}")
        print(f"  Result  : {result['prediction']}")
        print(f"  Phishing probability: {result['phishing_prob']:.2%}")
        print(f"  Safe probability    : {result['safe_prob']:.2%}")


# ─────────────────────────────────────────────────────────────
#  7.  ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

    print("\n  Generating synthetic email dataset …")
    df = generate_dataset(n_phishing=500, n_safe=500)

    clf, tfidf, hfe, results = train_and_evaluate(df, OUTPUT_DIR)

    run_demo(tfidf, hfe, clf)

    print("\n" + "═" * 60)
    print("  All outputs saved to:", OUTPUT_DIR)
    print("═" * 60 + "\n")
