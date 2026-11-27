import random
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load the files
sample = pd.read_csv("sample.csv")
test = pd.read_csv("test.csv")

# Fill missing values in techniques with "NONE"
sample["techniques"] = sample["techniques"].fillna("NONE")

# 2. Expand the 86 rows into ~2,500 rows using Data Augmentation
# (Adds typos, random noise words, and case changes just like test.csv)
def augment_text(text):
    words = str(text).split()
    if len(words) > 2 and random.random() < 0.5:
        # Randomly drop a word or add a random noise string like test.csv has
        noise = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=8))
        words.insert(random.randint(0, len(words)), noise)
    new_text = " ".join(words)
    if random.random() < 0.3:
        new_text = new_text.upper()
    elif random.random() < 0.3:
        new_text = new_text.lower()
    return new_text

augmented_rows = []
for _, row in sample.iterrows():
    # Keep the original row
    augmented_rows.append(row.to_dict())
    # Create 30 noisy variations of each row
    for _ in range(30):
        new_row = row.to_dict()
        new_row["text"] = augment_text(row["text"])
        augmented_rows.append(new_row)

train_df = pd.DataFrame(augmented_rows)
print(f"Training data expanded from {len(sample)} rows to {len(train_df)} rows!")

# 3. Convert text into numbers (TF-IDF)
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
X_train = vectorizer.fit_transform(train_df["text"].astype(str))
X_test = vectorizer.transform(test["text"].astype(str))

# 4. Train 3 Machine Learning models (one for label, one for techniques, one for action)
print("Training models...")
model_label = LogisticRegression(max_iter=1000)
model_label.fit(X_train, train_df["label"])

model_tech = LogisticRegression(max_iter=1000)
model_tech.fit(X_train, train_df["techniques"])

model_action = LogisticRegression(max_iter=1000)
model_action.fit(X_train, train_df["action"])

# 5. Predict on all 500,000 rows of test.csv
print("Predicting on test.csv...")
pred_label = model_label.predict(X_test)
pred_tech = model_tech.predict(X_test)
pred_action = model_action.predict(X_test)
pred_conf = model_label.predict_proba(X_test).max(axis=1)  # Model's confidence (0 to 1)

# 6. Apply the competition's mandatory rule:
# Whenever label is 0 or 5, techniques MUST be "NONE" and action MUST be 0
for i in range(len(pred_label)):
    if pred_label[i] in [0, 5]:
        pred_tech[i] = "NONE"
        pred_action[i] = 0

# 7. Save final submission.csv
submission = pd.DataFrame({
    "id": test["id"],
    "label": pred_label,
    "techniques": pred_tech,
    "action": pred_action,
    "confidence": pred_conf.round(4)
})

submission.to_csv("submission.csv", index=False)
print("SUCCESS! submission.csv is saved and ready to upload!")
print(submission.head())