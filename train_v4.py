import os
import re
import unicodedata
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

def find_file(filename):
    if os.path.exists(filename):
        return filename
    for root, _, files in os.walk("/kaggle/input"):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"Could not find {filename}")

def balanced_sample(df, n_per_class, seed=42):
    if df.empty:
        return df
    parts = [g.sample(min(len(g), n_per_class), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts, ignore_index=True)

# 1. Deep Text Normalizer (homoglyphs, zero-width chars, leetspeak, Bangla digits)
HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "У": "Y", "Х": "X", "І": "I",
    "০": "0", "১": "1", "২": "2", "৩": "3", "৪": "4", "৫": "5", "৬": "6", "৭": "7", "৮": "8", "৯": "9",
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
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 2. Fine-Grained Technique (T1-T6) & Action (0-4) Detector
def infer_techniques_and_action(t, label):
    if label in [0, 5]:
        return "NONE", 0

    techs = []
    if re.search(r"(bkash|বিকাশ|nagad|নগদ|rocket|রকেট|upay|উপায়|dbbl|bank|ব্যাংক|daraz|দারাজ|grameenphone|gp|robi|banglalink|airtel|teletalk|steadfast|redx|paperfly|pathao|dhl|sundarban|customs|কাস্টমস|helpline|হেল্পলাইন|support|agent|officer|bdjobs|bangladesh bank)", t):
        techs.append("T1")
    if re.search(r"(block|ব্লক|band|বন্ধ|suspend|disable|off hoye|flagged|unusual|hack|kyc|nid|bhul kore|ভুল করে|vul e|wrong transfer|ferot|ফেরত|return|held|atke|আটকে|failed|cannot be delivered)", t):
        techs.append("T2")
    if re.search(r"(\btk\b|টাকা|\bbdt\b|fee|ফি|charge|চার্জ|duty|tax|deposit|invest|ইনভেস্ট|double|commission|কমিশন|refund|cashback|ক্যাশব্যাক|income|আয়|salary|বেতন|pay|পরিশোধ)", t):
        techs.append("T3")
    if re.search(r"(jitechen|জিতেছেন|winner|congratulations|অভিনন্দন|lottery|লটারি|lucky draw|reward|prize|পুরস্কার|gift|free \d+gb|spin and win|bonus|বোনাস)", t):
        techs.append("T4")
    if re.search(r"(urgent|জরুরি|now|এখনই|immediately|today|আজই|within \d+|\d+ hour|\d+ ghonta|ঘণ্টা|\d+ minute|মিনিট|expire|মেয়াদ|last chance|limited|hurry|click|ক্লিক)", t):
        techs.append("T5")
    if re.search(r"(telegram|টেলিগ্রাম|whatsapp|হোয়াটসঅ্যাপ|group|গ্রুপ|task|টাস্ক|like|subscribe|youtube|facebook|review|rating|ghor bose|ঘরে বসে|work from home|part time|part-time)", t):
        techs.append("T6")

    if not techs:
        defaults = {1: "T2", 2: "T4", 3: "T6", 4: "T1"}
        techs = [defaults[label]]

    if re.search(r"(otp|ওটিপি|pin|পিন|password|পাসওয়ার্ড|cvv|expiry|nid|verification code|কোডটি দিন|code din|code den)", t):
        action = 1
    elif re.search(r"(\.apk|download app|install|telegram|টেলিগ্রাম|whatsapp|হোয়াটসঅ্যাপ|join|call\s*\+?\d|dial\s*\*)", t):
        action = 4
    elif re.search(r"(send money|cash out|transfer|ferot|ফেরত|pay|পরিশোধ|deposit|fee|ফি|charge|চার্জ|duty|tk\s*pathan|টাকা পাঠান)", t):
        action = 2
    elif re.search(r"(http|hxxp|www\.|bit\.ly|tinyurl|link|লিংক|click|ক্লিক|confirm address|verify|form)", t):
        action = 3
    else:
        default_act = {1: 1, 2: 3, 3: 4, 4: 3}
        action = default_act[label]

    return "|".join(techs), action

# 3. High-Coverage Rule Labeler
def rule_label(raw_text):
    t = clean_text(raw_text)
    if not re.findall(r"[a-z\u0980-\u09ff]{2,}", t):
        return 0, "NONE", 0

    genuine_otp = re.search(r"(do not share|never share|kauke bolben na|kauke share korben na|kauke dibenna|kauke diben na|kauke deya jabe na|কাউকে দিবেন না|কাউকে শেয়ার করবেন না|never call you to ask|valid for \d+|meyad \d+)", t)
    if genuine_otp and not re.search(r"(flagged|kyc|block|ব্লক|suspend|bhul kore|ভুল করে|ferot|ফেরত|http|hxxp)", t):
        return 0, "NONE", 0

    if re.search(r"(out for delivery|delivered successfully|order #|tracking id|arrived at.*hub|ডেলিভারি সম্পন্ন)", t) and not re.search(r"(held|atke|আটকে|duty|fee|charge|hxxp|confirm address)", t):
        return 0, "NONE", 0

    if re.search(r"(otp|ওটিপি|pin|পিন|password|পাসওয়ার্ড|cvv|expiry|kyc|bhul kore|ভুল করে|vul e|wrong transfer|ferot din|ferot den|ফেরত দিন|account.*block|ব্লক হয়ে যাবে|account.*suspend|helpline.*code)", t):
        tech, act = infer_techniques_and_action(t, 1)
        return 1, tech, act

    if re.search(r"(jitechen|জিতেছেন|congratulations|অভিনন্দন|lottery|লটারি|lucky draw|spin and win|free \d+gb|ফ্রি \d+ জিবি|prize money|পুরস্কার জিতেছেন)", t):
        if re.search(r"(claim|click|ক্লিক|link|লিংক|fee|charge|tk|টাকা|apk|pete|পেতে|register)", t):
            tech, act = infer_techniques_and_action(t, 2)
            return 2, tech, act

    if re.search(r"(parcel|পার্সেল|package|প্যাকেজ|delivery|ডেলিভারি|courier|কুরিয়ার|customs|কাস্টমস|steadfast|redx|paperfly|pathao|dhl|sundarban|sa paribahan)", t):
        if re.search(r"(held|atke|আটকে|could not be delivered|duty|fee|charge|confirm address|address update|link|লিংক|hxxp|http)", t):
            tech, act = infer_techniques_and_action(t, 4)
            return 4, tech, act

    if re.search(r"(ঘরে বসে|ghor bose|work from home|work-from-home|part time|part-time|double your money|invest|ইনভেস্ট|daily income|দৈনিক আয়|আয় করুন|online job)", t):
        if re.search(r"(telegram|টেলিগ্রাম|whatsapp|হোয়াটসঅ্যাপ|like|youtube|subscribe|deposit|invest|task|টাস্ক|commission|কমিশন)", t):
            tech, act = infer_techniques_and_action(t, 3)
            return 3, tech, act

    if re.search(r"(discount|ডিসকাউন্ট|% off|ছাড়|flash sale|winter sale|eid sale|11\.11|12\.12|buy 1 get 1|promo code|use code|admission cholche|ভর্তি চলছে|installment|কিস্তিতে)", t):
        return 5, "NONE", 0

    return None

# 4. Rich Domain & Structural Features
def extract_domain_features(texts):
    feats = []
    for t in texts:
        s = t if isinstance(t, str) else ""
        has_link = float(bool(re.search(r"(https?://|hxxp://|www\.|t\.me/|bit\.ly/|tinyurl|\.xyz|\.top|\.click)", s)))
        has_apk = float(".apk" in s)
        has_money = float(bool(re.search(r"(\btk\b|টাকা|\bbdt\b|\bfee\b|\bcharge\b|\bcashback\b|\blottery\b|\bprize\b|ডিসকাউন্ট|ছাড়)", s)))
        has_cred = float(bool(re.search(r"(\botp\b|ওটিপি|\bpin\b|পিন|\bpassword\b|\bcvv\b|\bnid\b|\bkyc\b|\bcode\b)", s)))
        has_urgency = float(bool(re.search(r"(\burgent\b|জরুরি|block|ব্লক|suspend|expire|within \d+|hour|minute|ঘণ্টা|মিনিট)", s)))
        has_courier = float(bool(re.search(r"(parcel|পার্সেল|courier|customs|steadfast|redx|paperfly|pathao|dhl|sundarban)", s)))
        has_job = float(bool(re.search(r"(telegram|whatsapp|হোয়াটসঅ্যাপ|ghor bose|ঘরে বসে|task|invest|income|আয়)", s)))
        has_bangla = float(bool(re.search(r"[\u0980-\u09ff]", s)))
        msg_turns = float(s.count("|||") + 1)
        digit_ratio = sum(c.isdigit() for c in s) / max(len(s), 1)
        feats.append([has_link, has_apk, has_money, has_cred, has_urgency, has_courier, has_job, has_bangla, msg_turns, digit_ratio])
    return csr_matrix(np.array(feats, dtype=np.float32))

print("Loading datasets...")
sample = pd.read_csv(find_file("sample.csv"))
test = pd.read_csv(find_file("test.csv"))

sample["label"] = pd.to_numeric(sample["label"], errors="coerce").fillna(0).astype(int)
sample["techniques"] = sample["techniques"].fillna("NONE").astype(str)
sample["action"] = pd.to_numeric(sample["action"], errors="coerce").fillna(0).astype(int)

sample["clean"] = sample["text"].apply(clean_text)
test["clean"] = test["text"].apply(clean_text)

print("Stage 1: Generating rule pseudo-labels...")
rule_preds = [rule_label(x) for x in test["text"]]
pseudo_rows = [
    {"clean": test["clean"].iloc[idx], "label": int(r[0]), "techniques": str(r[1]), "action": int(r[2])}
    for idx, r in enumerate(rule_preds)
    if r is not None
]

pseudo_df = pd.DataFrame(pseudo_rows).drop_duplicates(subset=["clean"])
sample_repeated = pd.concat([sample[["clean", "label", "techniques", "action"]]] * 40, ignore_index=True)

if not pseudo_df.empty:
    balanced_pseudo = balanced_sample(pseudo_df, n_per_class=4000, seed=42)
    train_df = pd.concat([sample_repeated, balanced_pseudo], ignore_index=True)
else:
    train_df = sample_repeated

train_df = train_df.dropna(subset=["label", "techniques", "action"]).copy()
train_df["label"] = train_df["label"].astype(int)
train_df["techniques"] = train_df["techniques"].astype(str)
train_df["action"] = train_df["action"].astype(int)

print("Vectorizing text...")
word_vec = TfidfVectorizer(ngram_range=(1, 3), max_features=45000, sublinear_tf=True)
char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=55000, sublinear_tf=True)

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

print("Training Stage 1 model...")
clf_label = CalibratedClassifierCV(LinearSVC(C=1.5), cv=3).fit(X_train, train_df["label"])
probs_s1 = clf_label.predict_proba(X_test)
pred_s1 = clf_label.classes_[np.argmax(probs_s1, axis=1)]
conf_s1 = np.max(probs_s1, axis=1)

print("Stage 2: Adding high-confidence model pseudo-labels...")
hi_mask = (conf_s1 >= 0.90) & np.array([r is None for r in rule_preds])
hi_indices = np.where(hi_mask)[0]

extra_rows = []
for idx in hi_indices:
    lbl = int(pred_s1[idx])
    tech, act = infer_techniques_and_action(test["clean"].iloc[idx], lbl)
    extra_rows.append({"clean": test["clean"].iloc[idx], "label": lbl, "techniques": str(tech), "action": int(act)})

if extra_rows:
    extra_df = pd.DataFrame(extra_rows).drop_duplicates(subset=["clean"])
    extra_bal = balanced_sample(extra_df, n_per_class=2500, seed=42)
    train_df2 = pd.concat([train_df, extra_bal], ignore_index=True)
else:
    train_df2 = train_df

train_df2 = train_df2.dropna(subset=["label", "techniques", "action"]).copy()
train_df2["label"] = train_df2["label"].astype(int)
train_df2["techniques"] = train_df2["techniques"].astype(str)
train_df2["action"] = train_df2["action"].astype(int)

X_train2 = hstack([
    word_vec.transform(train_df2["clean"]),
    char_vec.transform(train_df2["clean"]),
    extract_domain_features(train_df2["clean"]),
])

print("Training final models on", len(train_df2), "rows...")
clf_label2 = CalibratedClassifierCV(LinearSVC(C=1.5), cv=3).fit(X_train2, train_df2["label"])
clf_tech2 = LinearSVC(C=1.5).fit(X_train2, train_df2["techniques"])
clf_action2 = LinearSVC(C=1.5).fit(X_train2, train_df2["action"])

print("Predicting final submission...")
probs_final = clf_label2.predict_proba(X_test)
pred_label = clf_label2.classes_[np.argmax(probs_final, axis=1)]
pred_conf = np.max(probs_final, axis=1)
pred_tech = clf_tech2.predict(X_test)
pred_action = clf_action2.predict(X_test)

for i, r in enumerate(rule_preds):
    if r is not None:
        if r[0] == 0 and not re.findall(r"[a-z\u0980-\u09ff]{2,}", test["clean"].iloc[i]):
            pred_label[i] = 0
            pred_conf[i] = 0.98
        elif pred_conf[i] < 0.75:
            pred_label[i] = r[0]
            pred_tech[i] = r[1]
            pred_action[i] = r[2]
            pred_conf[i] = 0.85

    if pred_label[i] in [0, 5]:
        pred_tech[i] = "NONE"
        pred_action[i] = 0
    else:
        if pred_tech[i] == "NONE" or pred_action[i] == 0:
            t_fix, a_fix = infer_techniques_and_action(test["clean"].iloc[i], int(pred_label[i]))
            if pred_tech[i] == "NONE":
                pred_tech[i] = t_fix
            if pred_action[i] == 0:
                pred_action[i] = a_fix

submission = pd.DataFrame({
    "id": test["id"],
    "label": pred_label,
    "techniques": pred_tech,
    "action": pred_action,
    "confidence": np.round(pred_conf, 4),
})

submission.to_csv("submission_v4.csv", index=False)
print("Saved submission_v4.csv successfully!")
print(submission["label"].value_counts())