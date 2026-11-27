import re
import unicodedata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# 1. Text Cleaner (Cyrillic homoglyphs, zero-width spaces, leetspeak, repeated chars)
HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "У": "Y", "Х": "X", "І": "I",
})

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    text = unicodedata.normalize("NFKC", text).translate(HOMOGLYPHS).lower()

    def deleet_word(match):
        w = match.group(0)
        if any(c.isalpha() for c in w):
            return w.translate(str.maketrans("013457", "oieast"))
        return w

    text = re.sub(r"\b[a-z0-9]+\b", deleet_word, text)
    text = re.sub(r"([a-z])\1{2,}", r"\1", text)
    return text.strip()

# 2. Lightweight Domain Features (fast, zero-overhead extra signals)
def extract_domain_features(texts):
    feats = []
    for t in texts:
        s = t if isinstance(t, str) else ""
        has_link = float(bool(re.search(r"(https?://|hxxp://|www\.|t\.me/|bit\.ly/|tinyurl)", s)))
        has_apk = float(".apk" in s)
        has_money = float(bool(re.search(r"(\btk\b|টাকা|\bbdt\b|\bfee\b|\bcharge\b|\bcashback\b|\blottery\b|\bprize\b)", s)))
        has_cred = float(bool(re.search(r"(\botp\b|\bpin\b|\bpassword\b|\bcvv\b|\bnid\b|\bkyc\b|\bcode\b)", s)))
        has_urgency = float(bool(re.search(r"(\burgent\b|block|suspend|expire|within\s+\d+|hour|minute|ঘণ্টা|মিনিট)", s)))
        has_bangla = float(bool(re.search(r"[\u0980-\u09ff]", s)))
        msg_turns = float(s.count("|||") + 1)
        digit_ratio = sum(c.isdigit() for c in s) / max(len(s), 1)
        feats.append([has_link, has_apk, has_money, has_cred, has_urgency, has_bangla, msg_turns, digit_ratio])
    return csr_matrix(np.array(feats, dtype=np.float32))

# 3. High-Precision Rule Labeler (priority order: 1 -> 2 -> 4 -> 3 -> 5 -> 0)
def rule_label(raw_text):
    t = clean_text(raw_text)
    if not re.findall(r"[a-z\u0980-\u09ff]{2,}", t):
        return 0, "NONE", 0

    genuine_otp = any(k in t for k in [
        "do not share", "never share", "kauke bolben na", "kauke share korben na",
        "kauke dibenna", "kauke diben na", "kauke deya jabe na",
        "never call you to ask", "valid for", "minute valid"
    ])
    if genuine_otp and "flagged" not in t and "kyc" not in t:
        return 0, "NONE", 0

    if any(k in t for k in ["otp", "pin", "password", "cvv", "expiry", "nid", "kyc", "bhul kore", "vul e", "wrong transfer", "ferot din", "ferot den"]):
        act = 1 if any(k in t for k in ["otp", "pin", "password", "cvv", "expiry", "nid", "code"]) else 2
        tech = "T1|T2" if any(b in t for b in ["bkash", "nagad", "rocket", "upay", "dbbl", "daraz", "bank", "helpline"]) else "T2"
        return 1, tech, act

    if any(k in t for k in ["jitechen", "জিতেছেন", "congratulations", "অভিনন্দন", "lottery", "lucky draw", "spin and win", "free 10gb"]):
        if any(k in t for k in ["claim", "click", "ক্লিক", "link", "fee", "charge", "tk", "টাকা", "apk", "pete", "পেতে"]):
            act = 4 if ".apk" in t else (2 if any(k in t for k in ["fee", "charge", "pay"]) else 3)
            return 2, "T4|T5", act

    if any(k in t for k in ["parcel", "পার্সেল", "package", "delivery", "ডেলিভারি", "courier", "customs", "steadfast", "redx", "paperfly", "pathao", "dhl", "sundarban", "sa paribahan"]):
        if any(k in t for k in ["held", "atke", "আটকে", "duty", "fee", "charge", "confirm address", "hxxp"]):
            act = 2 if any(k in t for k in ["fee", "charge", "duty", "pay", "পরিশোধ"]) else 3
            return 4, "T1|T3", act

    if any(k in t for k in ["ঘরে বসে", "ghor bose", "work-from-home", "part-time", "double your money", "invest", "commission", "আয় করুন"]):
        if any(k in t for k in ["telegram", "whatsapp", "হোয়াটসঅ্যাপ", "like", "youtube", "deposit", "invest", "task"]):
            act = 4 if any(k in t for k in ["telegram", "whatsapp", "হোয়াটসঅ্যাপ"]) else (2 if any(k in t for k in ["deposit", "invest"]) else 3)
            return 3, "T3|T6", act

    if any(k in t for k in ["discount", "offer", "flash sale", "winter sale", "11.11", "buy 1 get 1", "promo", "use code", "admission cholche", "installment"]):
        return 5, "NONE", 0

    return None

print("Loading datasets...")
sample = pd.read_csv("sample.csv")
test = pd.read_csv("test.csv")

sample["label"] = pd.to_numeric(sample["label"], errors="coerce").fillna(0).astype(int)
sample["techniques"] = sample["techniques"].fillna("NONE").astype(str)
sample["action"] = pd.to_numeric(sample["action"], errors="coerce").fillna(0).astype(int)

sample["clean"] = sample["text"].apply(clean_text)
test["clean"] = test["text"].apply(clean_text)

print("Generating deduplicated pseudo-labels...")
rule_preds = [rule_label(x) for x in test["text"]]
pseudo_rows = [
    {"clean": test["clean"].iloc[idx], "label": r[0], "techniques": r[1], "action": r[2]}
    for idx, r in enumerate(rule_preds)
    if r is not None
]

pseudo_df = pd.DataFrame(pseudo_rows).drop_duplicates(subset=["clean"])
sample_repeated = pd.concat([sample[["clean", "label", "techniques", "action"]]] * 30, ignore_index=True)

if not pseudo_df.empty:
    balanced_pseudo = pseudo_df.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(len(g), 2500), random_state=42)
    )
    train_df = pd.concat([sample_repeated, balanced_pseudo], ignore_index=True)
else:
    train_df = sample_repeated

train_df = train_df.dropna(subset=["label", "techniques", "action"]).copy()
train_df["label"] = train_df["label"].astype(int)
train_df["techniques"] = train_df["techniques"].astype(str)
train_df["action"] = train_df["action"].astype(int)

print("Training rows:", len(train_df))

word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=45000, sublinear_tf=True)

X_train = hstack([
    word_vec.fit_transform(train_df["clean"]),
    char_vec.fit_transform(train_df["clean"]),
    extract_domain_features(train_df["clean"]),
])
X_test = hstack([
    word_vec.transform(test["clean"]),
    char_vec.transform(test["clean"]),
    extract_domain_features(test["clean"]),
])

print("Training calibrated linear SVMs...")
clf_label = CalibratedClassifierCV(LinearSVC(C=1.5), cv=3).fit(X_train, train_df["label"])
clf_tech = CalibratedClassifierCV(LinearSVC(C=1.5), cv=3).fit(X_train, train_df["techniques"])
clf_action = CalibratedClassifierCV(LinearSVC(C=1.5), cv=3).fit(X_train, train_df["action"])

print("Predicting on test set...")
probs_label = clf_label.predict_proba(X_test)
pred_label = clf_label.classes_[np.argmax(probs_label, axis=1)]
pred_conf = np.max(probs_label, axis=1)
pred_tech = clf_tech.predict(X_test)
pred_action = clf_action.predict(X_test)

for i, r in enumerate(rule_preds):
    if r is not None and r[0] == 0 and not re.findall(r"[a-z\u0980-\u09ff]{2,}", test["clean"].iloc[i]):
        pred_label[i] = 0
        pred_conf[i] = 0.95
    if pred_label[i] in [0, 5]:
        pred_tech[i] = "NONE"
        pred_action[i] = 0

submission = pd.DataFrame({
    "id": test["id"],
    "label": pred_label,
    "techniques": pred_tech,
    "action": pred_action,
    "confidence": np.round(pred_conf, 4),
})

submission.to_csv("submission_v3.csv", index=False)
print("Saved submission_v3.csv successfully!")
print(submission["label"].value_counts())