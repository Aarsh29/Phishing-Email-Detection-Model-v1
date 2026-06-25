# -*- coding: utf-8 -*-
"""
=======================================================
  Phishing Email Detector — ML Training Script
  Run once: python train_model.py
=======================================================
"""

import re
import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import csr_matrix, hstack

# ─────────────────────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────────────────────

PHISHING_DATA = [
    ("URGENT: Account Compromised!", "Dear Customer, We detected unusual activity on your account. Click http://malicious-login.tk/verify to secure it NOW! Enter your credentials: username, password, SSN. Failure to act in 24 hours will result in permanent suspension."),
    ("Action Required: Verify PayPal", "Hello, Your PayPal account has been limited. Visit http://paypal-secure.xyz/login immediately. Provide your full name, DOB and credit card number to verify your identity."),
    ("Bank Account Suspended", "IMPORTANT NOTICE: Your Chase bank account shows suspicious transactions. Click http://chase-verify.ml/secure NOW. We need your account number and PIN to protect your funds immediately."),
    ("FREE iPhone 15 Pro Winner!", "Congratulations! You have been randomly selected to receive a FREE iPhone 15 Pro. Click http://prize-claim.gq/iphone to claim. Limited time offer! Act NOW before it expires!"),
    ("$1000 Amazon Gift Card", "You have WON $1000 Amazon Gift Card! Click http://amazon-gift.cf/claim to redeem. Please verify by entering your credit card info for identity confirmation. Urgent!"),
    ("Security Alert: Login Detected", "Security Alert! We noticed login from Russia. If this was not you, IMMEDIATELY click http://microsoft-support.tk/verify and change your password. Urgent action required to protect account!"),
    ("Password Expires in 24 Hours", "Your password expires in 24 hours. To continue using our service, update now at http://password-reset.gq/update. Enter current and new password immediately. Failure = account locked permanently."),
    ("IRS Tax Refund $2300", "FINAL NOTICE from IRS: You are owed $2,300 refund. Fill form at http://irs-refund.ml/claim. Provide SSN, bank routing and account number to receive direct deposit. Act fast!"),
    ("Apple ID Security Alert", "Apple ID Alert: Used in Miami, FL. If not you, click http://apple-id.tk/verify NOW! Your data and purchases at risk. Enter Apple ID and password to secure your account immediately."),
    ("Netflix Billing Failed", "Netflix billing failed. Update payment method at http://netflix-billing.gq/update within 24hrs to avoid suspension. Enter card number, expiry and CVV code immediately to keep access."),
    ("Verify Your Email - Urgent!", "Your email account will be deactivated unless you verify it at http://email-verify.cf/confirm. Click the link and enter your username and password right away. Account expires today!"),
    ("Bank Transfer Confirmation Needed", "A wire transfer of $5,000 was initiated from your account. If unauthorized, click http://bank-secure.tk/cancel immediately and enter your account credentials to stop it."),
    ("Lottery Winner Notification", "Congratulations! You have won $50,000 in the International Lottery. To claim your prize, send your full name, address, and bank details to claims@lottery-winner.gq immediately!"),
    ("Microsoft Account Suspended", "Your Microsoft account has been suspended due to suspicious activity. Visit http://ms-account-verify.ml/login with your credentials to restore access within 24 hours or lose all data."),
    ("DHL Package Delivery Failed", "Your DHL package could not be delivered. Pay the customs fee of $2.99 at http://dhl-delivery.tk/pay with your credit card to release your package. Respond within 48 hours."),
    ("Amazon Order Cancelled", "Your Amazon order has been cancelled due to payment issues. Click http://amazon-verify.gq/payment to update your billing information immediately and restore your account."),
    ("Social Security Number Alert", "ALERT: Your social security number has been compromised. Contact us at http://ssa-secure.ml/verify with your SSN, DOB and address to prevent identity theft. Act NOW!"),
    ("Crypto Wallet Verification", "Your crypto wallet requires verification. Send 0.01 BTC to http://wallet-verify.cf/verify for authentication. Once verified, receive 10x your deposit. Limited time offer!"),
    ("HR Department: Action Required", "Dear Employee, Your HR records require immediate update. Login at http://hr-portal.tk/login with your company credentials. Failure to update within 24 hours will result in payroll issues."),
    ("COVID Relief Fund Available", "You qualify for a $1,400 COVID relief payment! Claim at http://relief-fund.gq/claim. Provide your SSN and banking details to receive direct deposit. Government approved program!"),
]

SAFE_DATA = [
    ("Meeting Agenda - Q2 Review", "Hi team, please find attached the agenda for our Monday Q2 review meeting at 10 AM in Conference Room B. We will cover sales performance, marketing metrics, and product roadmap updates. Best regards, Sarah from Management."),
    ("Your Order #38291 Has Shipped", "Good news! Your order #38291 for Wireless Headphones has shipped via FedEx. Tracking number: 794644792798. Expected delivery: June 28. Visit fedex.com to track your package. Thank you for shopping with us!"),
    ("Python Newsletter - Weekly Tips", "This week in Python: We cover list comprehensions, decorators, and async programming. Read more at our blog: blog.pythontips.com. To unsubscribe, click here. Happy coding! The Python Weekly team."),
    ("Team Lunch Invitation Friday", "Hi everyone, You are invited to the team lunch on Friday at Noon at Bella Italia restaurant, 123 Main St. Please RSVP by Wednesday. Looking forward to seeing you all! Cheers, John from HR"),
    ("Project Deadline Extension", "Following up on our discussion about the project deadline. I believe we can extend to July 15 given the scope changes. Please review the updated timeline in the attached document and let me know your thoughts."),
    ("Monthly Bank Statement Ready", "Your bank statement for June 2024 is now available in your online banking portal. Log in at chase.com to view transactions and download your PDF statement. Questions? Call 1-800-935-9935."),
    ("Welcome to TechForum Community", "Welcome to TechForum! Your account has been created successfully. Username: john_doe. Explore topics at forum.techforum.com. Read our community guidelines in your profile. Happy discussing!"),
    ("Performance Review Reminder", "Reminder: Your annual performance review is scheduled for July 5 at 2 PM with your manager. Please complete the self-assessment form by June 30 and submit via the HR portal. HR Team"),
    ("Purchase Receipt #INV-2024", "Thank you for your purchase! Receipt #INV-20240623. Items: Python for Everybody ($29.99). Total: $29.99. Questions? Contact support@bookstore.com. Your satisfaction is guaranteed. Receipt attached."),
    ("New Comment on Your Article", "Alex left a comment on your article Getting Started with Machine Learning: Great introduction! Very clear explanations. View and reply at medium.com/notifications. Click to see all comments."),
    ("Flight Booking Confirmation", "Your flight booking is confirmed! Flight AA123 from NYC to LA on July 10 at 8:30 AM. Booking reference: ABC123. Check in online at aa.com starting 24 hours before departure. Have a great trip!"),
    ("Birthday Wishes from the Team", "Happy Birthday! Wishing you a fantastic day filled with joy and celebration. The entire team wanted to send you our warmest wishes. Enjoy your special day! Best wishes from everyone at the office."),
    ("Version 3.2 Release Notes", "We are excited to announce version 3.2 of our software! New features include dark mode, improved performance, and bug fixes. Download the update from our official website. Read full release notes in the changelog."),
    ("Weekly Industry Digest", "This week in tech: AI advances, new programming frameworks, and cybersecurity updates. Read the full digest at our website. Subscribe to stay informed. Curated news for professionals. Unsubscribe anytime."),
    ("Newsletter Subscription Confirmed", "Thanks for subscribing to our newsletter! You will receive weekly updates on technology, programming, and industry news. Manage your preferences in your account settings. First edition arrives Monday!"),
    ("Zoom Meeting Scheduled", "A Zoom meeting has been scheduled for Thursday at 3 PM EST. Topic: Product roadmap review. Join link: zoom.us/j/123456789. Meeting ID: 123 456 789. Please join 5 minutes early. Looking forward to it!"),
    ("GitHub Repository Updated", "Your repository python-ml-project has been updated. 3 new commits by contributor jane-doe including feature/new-algorithm. Review the changes at github.com/yourname/python-ml-project. Merge or comment on the PR."),
    ("Conference Registration Confirmed", "Your registration for PyCon 2024 is confirmed! Event dates: April 19-27, 2024 in Pittsburgh, PA. Your ticket number: PC2024-12345. Download your badge and view the schedule at pycon.org. See you there!"),
    ("Gym Membership Renewal", "Your gym membership expires on July 31. Renew online at our website or visit the front desk. Members who renew by June 30 get a 10% discount. Questions? Call us at 555-GYM-0001. Stay fit!"),
    ("Library Book Due Reminder", "Reminder: The book The Clean Coder is due back at the library on June 25. You can renew it online at library.org if you need more time. Avoid late fees by returning or renewing on time. Thank you!"),
]

def augment(data, n=500):
    rng = np.random.default_rng(42)
    out = []
    for i in range(n):
        subj, body = data[i % len(data)]
        noise = f" [ref:{rng.integers(10000,99999)}]"
        out.append((subj + noise, body))
    return out


PHISHING_KEYWORDS = [
    "urgent", "verify", "suspend", "click here", "limited time", "winner",
    "prize", "free", "login", "password", "update", "confirm", "bank",
    "credit card", "ssn", "social security", "act now", "immediately",
    "expire", "compromised", "alert", "unusual activity", "refund",
    "congratulations", "selected", "claim", "credentials", "account number",
    "routing number", "pin", "dob", "billing", "payment failed",
]

SUSPICIOUS_TLDS = [".tk", ".ml", ".gq", ".cf", ".xyz", ".top", ".club", ".work", ".loan", ".bid", ".win"]


# ─────────────────────────────────────────────────────────────
#  Feature Extractor
# ─────────────────────────────────────────────────────────────

class HandcraftedFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            text = text if isinstance(text, str) else ""
            low  = text.lower()
            urls = re.findall(r"http[s]?://\S+", text)

            rows.append([
                len(urls),                                                          # url_count
                int(any(any(t in u.lower() for t in SUSPICIOUS_TLDS) for u in urls)),  # suspicious_url
                int(bool(re.search(r"https?://\d{1,3}\.\d{1,3}", text))),          # ip_in_url
                sum(kw in low for kw in PHISHING_KEYWORDS),                         # keyword_hits
                text.count("!"),                                                    # exclamations
                sum(c.isupper() for c in text if c.isalpha()) / max(len([c for c in text if c.isalpha()]), 1),  # caps_ratio
                sum(c.isdigit() for c in text) / max(len(text), 1),               # digit_ratio
                np.mean([len(w) for w in text.split()]) if text.split() else 0,   # avg_word_len
                int(any(s in low for s in ["ssn","credit card","pin","password","account number","routing","dob"])),  # sensitive_words
                len(text),                                                          # length
                text.count("?"),                                                    # questions
                text.count("$"),                                                    # dollar_signs
                int(bool(re.search(r"\b(24|48)\s*hour", low))),                   # time_pressure
                len(re.findall(r"\b[A-Z]{2,}\b", text)),                          # all_caps_words
            ])
        return np.array(rows)


# ─────────────────────────────────────────────────────────────
#  Train
# ─────────────────────────────────────────────────────────────

def train():
    print("  Generating dataset...")
    ph_aug = augment(PHISHING_DATA, 500)
    sf_aug = augment(SAFE_DATA, 500)

    rows = []
    for subj, body in ph_aug:
        rows.append({"subject": subj, "body": body, "label": 1})
    for subj, body in sf_aug:
        rows.append({"subject": subj, "body": body, "label": 0})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)

    combined = df["subject"] + " " + df["body"]
    y = df["label"].values

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        combined, y, test_size=0.2, stratify=y, random_state=42)

    print("  Training TF-IDF...")
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=6000,
                             sublinear_tf=True, strip_accents="unicode",
                             analyzer="word", stop_words="english")
    X_tr_tfidf = tfidf.fit_transform(X_train_txt)
    X_te_tfidf = tfidf.transform(X_test_txt)

    print("  Extracting hand-crafted features...")
    hfe = HandcraftedFeatureExtractor()
    X_tr_hf = csr_matrix(hfe.fit_transform(X_train_txt))
    X_te_hf = csr_matrix(hfe.transform(X_test_txt))

    X_train = hstack([X_tr_tfidf, X_tr_hf])
    X_test  = hstack([X_te_tfidf, X_te_hf])

    print("  Training Random Forest...")
    clf = RandomForestClassifier(n_estimators=300, max_depth=25,
                                  min_samples_split=4, class_weight="balanced",
                                  random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm  = confusion_matrix(y_test, y_pred).tolist()

    print(f"\n  Model Performance:")
    print(f"    Accuracy : {acc:.4f}")
    print(f"    F1-Score : {f1:.4f}")
    print(f"    AUC-ROC  : {auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Safe','Phishing'])}")

    # Save
    os.makedirs("model", exist_ok=True)
    bundle = {
        "tfidf": tfidf,
        "hfe": hfe,
        "clf": clf,
        "keywords": PHISHING_KEYWORDS,
        "suspicious_tlds": SUSPICIOUS_TLDS,
        "metrics": {"accuracy": acc, "f1": f1, "auc": auc},
        "feature_names": (
            tfidf.get_feature_names_out().tolist() +
            ["url_count","suspicious_url","ip_in_url","keyword_hits",
             "exclamations","caps_ratio","digit_ratio","avg_word_len",
             "sensitive_words","length","questions","dollar_signs",
             "time_pressure","all_caps_words"]
        ),
        "feature_importances": clf.feature_importances_.tolist(),
    }
    with open("model/phishing_model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    # Save metrics as JSON for the UI
    with open("model/metrics.json", "w") as f:
        json.dump({"accuracy": acc, "f1": f1, "auc": auc,
                   "train_size": len(y_train), "test_size": len(y_test),
                   "cm": cm}, f, indent=2)

    print("  Model saved to model/phishing_model.pkl")


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  PHISHING DETECTOR — MODEL TRAINER")
    print("="*50 + "\n")
    train()
    print("\n  Done! Run: python app.py")
