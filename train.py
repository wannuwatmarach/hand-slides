"""Step 2 - train and compare gesture models (and the hand-written rules).

    python train.py               # our data + the public dataset (data/public)
    python train.py --no-public   # our data only

Training data = data/gestures.csv (our own hands) + public dataset (always training only).
Test data     = our own hands the model has not seen:
                2+ people -> the last person; 1 person -> half of their data;
                no own data yet -> 20% of the public data.
Saves gesture_model.joblib (best model), confusion_matrix.png and the results
(data/training_runs.jsonl, mirrored to MongoDB).
"""
import argparse
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import db
from common import CLF_PATH, rule_gesture
from augment import augment
from public_data import load_public, mirror

ap = argparse.ArgumentParser()
ap.add_argument("--no-public", action="store_true", help="don't use the public dataset")
ap.add_argument("--no-augment", action="store_true", help="don't add augmented copies (see augment.py)")
args = ap.parse_args()

print("Reading from:", db.backend())
own = db.load_samples()
pub = pd.DataFrame(columns=own.columns) if args.no_public else load_public(mirror=False)
print(f"own data: {len(own)} samples from {own['person'].nunique()} people  |  public: {len(pub)} "
      f"({pub['session'].str.split('-').str[0].value_counts().to_dict() if len(pub) else {}})")
if len(own) + len(pub) < 20:
    sys.exit("Not enough data yet - collect some gestures first (collect.py).")

# ---------------- split: test only on OUR hands
people = list(own["person"].unique())
if len(people) >= 2:
    test_mask = (own["person"] == people[-1]).values
    test_df, train_own = own[test_mask], own[~test_mask]
    test_on = f"unseen person: {people[-1]}"
elif len(people) == 1:
    strat = own["label"] if own["label"].value_counts().min() >= 2 else None
    train_own, test_df = train_test_split(own, test_size=0.5, stratify=strat, random_state=42)
    test_on = f"half of {people[0]}'s data"
elif (pub["session"] == "hagrid-test").any():
    # no own data yet: test on HaGRID's test people, who are never in training
    test_mask = (pub["session"] == "hagrid-test").to_numpy()
    pub, test_df = pub[~test_mask], pub[test_mask]
    train_own = own
    test_on = f"HaGRID test set: {test_df['person'].nunique()} unseen people (no own data yet)"
else:
    pub, test_df = train_test_split(pub, test_size=0.2, stratify=pub["label"], random_state=42)
    train_own = own
    test_on = "20% of the public dataset (no own data yet)"
held_out = test_df if len(people) == 0 else pub.iloc[0:0]
pub = mirror(pub)          # mirrored copies only AFTER the split, so no twin leaks into the test
COPIES = 0 if args.no_augment else (2 if len(pub) + len(train_own) < 20000 else 1)   # keep training quick
train_df = augment(pd.concat([train_own, pub], ignore_index=True), COPIES)   # test data stays real
if COPIES:
    print(f"augmentation: +{COPIES} tilted/stretched/jittered copies of every training hand")
print("Test on", test_on, "\n")
print("training samples per gesture:")
print(train_df.groupby("label").size().to_string(), "\n")

X_tr = train_df[db.FEATURE_COLS].to_numpy(np.float32)
y_tr = train_df["label"].to_numpy()
X_te = test_df[db.FEATURE_COLS].to_numpy(np.float32)
y_te = test_df["label"].to_numpy()

# ---------------- baseline: the hand-written rules
results = {}
rules_pred = np.array([rule_gesture(x.reshape(21, 2)) for x in X_te])
results["Rules (no training)"] = accuracy_score(y_te, rules_pred)
print(f"{'Rules (no training)':24s} accuracy = {results['Rules (no training)']:.3f}")

models = {
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "Random Forest": RandomForestClassifier(300, random_state=42, n_jobs=-1),
    "Neural Net (MLP)": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=800, random_state=42,
                                                                      early_stopping=True)),
}
for name, model in models.items():
    model.fit(X_tr, y_tr)
    results[name] = accuracy_score(y_te, model.predict(X_te))
    print(f"{name:24s} accuracy = {results[name]:.3f}")

# how good is the public data alone on our hands? (only gestures it knows)
public_only = None
if len(pub) and len(own):
    known = np.isin(y_te, pub["label"].unique())
    if known.any():
        m = make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=800, random_state=42,
                                                          early_stopping=True))
        m.fit(pub[db.FEATURE_COLS].to_numpy(np.float32), pub["label"].to_numpy())
        public_only = accuracy_score(y_te[known], m.predict(X_te[known]))
        print(f"{'(public data only, MLP)':24s} accuracy = {public_only:.3f}  on our {known.sum()} test samples")

best_name = max(models, key=lambda n: results[n])
best, best_acc = models[best_name], results[best_name]
pred = best.predict(X_te)
print(f"\nBest: {best_name} ({best_acc:.3f})\n")
print(classification_report(y_te, pred, zero_division=0))

# ---------------- learning curve: does more of our data still help?
# Train the best model on 0%, 25%, 50%, 75%, 100% of our own training data (+ public data)
# and test on the same unseen hands. If the last steps don't improve, collecting more won't help.
curve, verdict = [], ""
if len(train_own) >= 40:
    rng = np.random.default_rng(0)
    order = rng.permutation(len(train_own))
    for frac in ([0.0] if len(pub) else []) + [0.25, 0.5, 0.75, 1.0]:
        part = train_own.iloc[order[:int(len(train_own) * frac)]]
        d = augment(pd.concat([part, pub], ignore_index=True), COPIES)
        if d["label"].nunique() < 2:
            continue
        m = clone(best).fit(d[db.FEATURE_COLS].to_numpy(np.float32), d["label"].to_numpy())
        acc = accuracy_score(y_te, m.predict(X_te))
        curve.append({"own_fraction": frac, "own_samples": int(len(part)), "accuracy": round(float(acc), 4)})
    print("\nlearning curve (our data used -> accuracy on unseen hands):")
    for c in curve:
        print(f"  {c['own_fraction']:>4.0%}  {c['own_samples']:5d} samples  ->  {c['accuracy']:.3f}")
    last, prev = curve[-1]["accuracy"], curve[-2]["accuracy"] if len(curve) > 1 else 0
    gain = last - prev
    if len(people) < 2:
        verdict = "ควรมีข้อมูลอย่างน้อย 2 คน เพื่อทดสอบกับมือที่โมเดลไม่เคยเห็นจริง ๆ"
    elif last >= 0.95 and gain < 0.01:
        verdict = f"พอแล้ว ✅ แม่น {last:.0%} และเพิ่มข้อมูลแล้วไม่ดีขึ้นอีก"
    elif gain >= 0.01:
        verdict = f"ยังดีขึ้นอยู่ (+{gain:.1%} จากข้อมูลส่วนสุดท้าย) ควรเก็บข้อมูลเพิ่มอีก 1–2 คน"
    else:
        verdict = (f"นิ่งแล้วที่ {last:.0%} แต่ยังไม่ถึง 95%: ดู confusion matrix ว่าท่าไหนสับสน "
                   "แล้วเก็บท่านั้นเพิ่ม หรือเก็บในแสงที่ต่างกัน")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([c["own_samples"] for c in curve], [c["accuracy"] for c in curve], "o-", color="#FF7A45", lw=2)
    ax.axhline(0.95, color="#A3A7B5", ls="--", lw=1)
    ax.set_xlabel("own samples used for training (+ public data)")
    ax.set_ylabel("accuracy on unseen hands")
    ax.set_title(f"Learning curve - {best_name}")
    ax.set_ylim(min(0.5, min(c["accuracy"] for c in curve) - 0.05), 1.01)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=120)
    plt.close(fig)
    print("verdict:", verdict, "\nsaved learning_curve.png")
elif len(own) == 0:
    verdict = "ยังไม่มีข้อมูลของเรา: ใช้ dataset สาธารณะไปก่อนได้ ถ้าจะวัดผลกับมือจริง ให้เก็บ 2–3 คน"
else:
    verdict = "ข้อมูลของเรายังน้อย เก็บเพิ่มให้ได้คนละ 120 ตัวอย่างต่อท่า แล้วเทรนใหม่"
if verdict and not curve:
    print("verdict:", verdict)

labels = sorted(set(y_te) | set(pred))
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_te, pred, labels=labels, ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"{best_name} - accuracy {best_acc:.2%}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)

# final model: everything we have
all_df = augment(pd.concat([own, pub, mirror(held_out)], ignore_index=True), COPIES)
best.fit(all_df[db.FEATURE_COLS].to_numpy(np.float32), all_df["label"].to_numpy())
joblib.dump(best, CLF_PATH)
print("saved", CLF_PATH, "and confusion_matrix.png  (gestures known:", ", ".join(best.classes_) + ")")

db.save_training_run({
    "samples": int(len(own)),
    "public_samples": int(len(pub) // 2 + len(held_out)),
    "per_label": {k: int(v) for k, v in train_df["label"].value_counts().items()},
    "people": [str(p) for p in people],
    "test_on": test_on,
    "accuracy": {k: round(float(v), 4) for k, v in results.items()},
    "public_only_accuracy": None if public_only is None else round(float(public_only), 4),
    "best": best_name,
    "augmented_copies": COPIES,
    "learning_curve": curve,
    "verdict": verdict,
    "classes": [str(c) for c in best.classes_],
    "report": classification_report(y_te, pred, zero_division=0, output_dict=True),
    "confusion": {"labels": [str(l) for l in labels],
                  "matrix": confusion_matrix(y_te, pred, labels=labels).tolist()},
})
print("results saved to data/training_runs.jsonl"
      + (f" and MongoDB {db.DB_NAME}.training_runs" if db.get_db() is not None else ""))
