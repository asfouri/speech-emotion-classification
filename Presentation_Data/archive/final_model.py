"""Step 6: train the final model once and evaluate it on the 19 held-out test actors.

Final pipeline, chosen with the 5 training folds only:
  preprocessing  high-pass 80 Hz + silence trimming    (compare_preprocessing.py)
  features       all 121                               (select_features.py)
  model          SVC, C=1, gamma="scale"               (lazy_compare.py, tune_models.py)

Trains on the 72 training actors, scores the test actors ONCE, saves the model
for predict.py. Run it after compare_preprocessing.py has built
data/processed/features_highpass_only.csv.

  python final_model.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import feature_columns
from src.splits import load_splits

features = pd.read_csv("data/processed/features_highpass_only.csv")
table = load_splits().merge(features, on="filename", validate="one_to_one")
columns = feature_columns(table)
train, test = table[table["split"] == "train"], table[table["split"] == "test"]
print(f"Training on {train['actor'].nunique()} actors ({len(train)} recordings), "
      f"testing on {test['actor'].nunique()} unseen actors ({len(test)} recordings)")

model = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", SVC(C=1, gamma="scale")),
])
model.fit(train[columns], train["emotion"])
predicted = model.predict(test[columns])

y = test["emotion"]
print(f"\nTest balanced accuracy: {balanced_accuracy_score(y, predicted):.3f}")
print(f"Test accuracy:          {accuracy_score(y, predicted):.3f}")
print(f"Test macro F1:          {f1_score(y, predicted, average='macro'):.3f}\n")
print(classification_report(y, predicted, digits=3))

Path("results").mkdir(exist_ok=True)
display = ConfusionMatrixDisplay.from_predictions(y, predicted, normalize="true", values_format=".2f", cmap="Blues")
display.ax_.set_title("Final SVC on the 19 test actors (rows = true emotion, share of each row)")
display.figure_.set_size_inches(8, 6.5)
display.figure_.tight_layout()
display.figure_.savefig("results/confusion_matrix_test.png", dpi=150)
pd.DataFrame(classification_report(y, predicted, output_dict=True)).T.round(3).to_csv("results/final_test_report.csv")

Path("models").mkdir(exist_ok=True)
joblib.dump({"model": model, "columns": columns}, "models/emotion_svc.joblib")
print("Saved results/confusion_matrix_test.png, results/final_test_report.csv and models/emotion_svc.joblib")
plt.show()
