# Diabetes prediction with K-Nearest Neighbors (Pima Indians Diabetes).
#
# Methodology fix (see README): the original notebook (1) treated 0 values in
# Glucose / BloodPressure / SkinThickness / Insulin / BMI as real
# measurements, although 0 means "not measured" for those columns;
# (2) fitted StandardScaler on the whole dataset -- including the Outcome
# column -- before the train/test split, leaking test statistics into
# training; and (3) chose the dropped features and K by comparing scores on
# the test set. This version keeps the same overall structure and the same
# 80/20 split (`random_state=42`), but:
#   * converts impossible zeros to NaN and median-imputes them,
#   * splits FIRST and fits imputation + scaling inside an sklearn Pipeline
#     on training data only, and
#   * chooses the feature set and K by cross-validation on the training set,
#     scoring the held-out test set once at the end.
# The original exact transcription from the PDF is preserved in git history.
#
# Data note: the original Kaggle copy (uciml/pima-indians-diabetes-database)
# is no longer downloadable. The metrics in the README were produced on a
# substitute copy of the same 768-row Pima dataset obtained from OpenML
# (sourced from UCI), saved locally as data/diabetes.csv -- they are NOT
# metrics on the original Kaggle file. See data/README.md.

# %% [markdown]
# # Diabetes Prediction — K-Nearest Neighbors
#
# Classifies diabetes outcome from routine diagnostic measurements with a
# leakage-free pipeline: impossible zeros are treated as missing, the data
# is split first, imputation/scaling are fitted on training data only, and
# K plus the feature set are chosen by cross-validation, not by test score.

# %%
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# %%
df = pd.read_csv("data/diabetes.csv")
df.shape

# %%
df.isnull().sum()

# %% [markdown]
# `isnull()` finds nothing — but that does **not** mean the data is clean.
# A value of 0 is physiologically impossible for `Glucose`,
# `BloodPressure`, `SkinThickness`, `Insulin` and `BMI`; in this dataset it
# encodes "not measured". (0 *is* valid for `Pregnancies`.)

# %%
zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("Zero counts in columns where 0 means 'not measured':")
print((df[zero_as_missing] == 0).sum())

df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)
print("\nMissing values after converting those zeros to NaN:")
print(df.isnull().sum())

# %%
# Split FIRST (same 80/20 split and seed as the original notebook, so the
# before/after metrics are comparable). Nothing is fitted before this point;
# imputation and scaling happen inside the pipeline below.
all_features = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
# The 6-feature set the original notebook arrived at by dropping the two
# weakest correlates. Here it is only a *candidate*: cross-validation on the
# training set decides between it and using all 8 features.
reduced_features = [c for c in all_features if c not in ("BloodPressure", "SkinThickness")]

X_train, X_test, y_train, y_test = train_test_split(
    df[all_features], df["Outcome"], test_size=0.2, random_state=42
)
print(f"Train: {len(X_train)} patients, Test: {len(X_test)} patients")

# %%
# Correlation heatmap on the TRAINING split only (for context; it is not
# used to select features -- cross-validation does that below).
corr = pd.concat([X_train, y_train], axis=1).corr()
fig = px.imshow(
    corr,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    labels=dict(color="Correlation"),
    title="Feature correlation (training split only)",
)
fig.show()

# %% [markdown]
# ## Choosing K and the feature set by cross-validation
#
# For each candidate feature set and each K, 5-fold stratified CV on the
# training set refits the imputer and scaler inside every fold. The
# configuration with the best mean CV accuracy is selected; the test set is
# not touched during selection.

# %%
def make_model(k):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=k)),
        ]
    )


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for name, cols in [("all 8 features", all_features), ("6 features", reduced_features)]:
    for k in [3, 5, 7, 9, 11, 13, 15]:
        scores = cross_val_score(
            make_model(k), X_train[cols], y_train, cv=cv, scoring="accuracy"
        )
        results.append(
            {
                "feature_set": name,
                "K": k,
                "cv_accuracy_mean": scores.mean(),
                "cv_accuracy_std": scores.std(),
            }
        )

cv_table = pd.DataFrame(results).sort_values("cv_accuracy_mean", ascending=False)
cv_table

# %%
best = cv_table.iloc[0]
best_features = all_features if best["feature_set"] == "all 8 features" else reduced_features
best_k = int(best["K"])
print(
    f"Selected by CV: {best['feature_set']}, K={best_k} "
    f"(CV accuracy {best['cv_accuracy_mean']:.4f} +/- {best['cv_accuracy_std']:.4f})"
)

# %% [markdown]
# ## Final model — test set scored once

# %%
model = make_model(best_k)
model.fit(X_train[best_features], y_train)
y_pred = model.predict(X_test[best_features])

print(f"Test accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Test precision: {precision_score(y_test, y_pred):.4f}")
print(f"Test recall:    {recall_score(y_test, y_pred):.4f}")
print(f"Test F1:        {f1_score(y_test, y_pred):.4f}")

# %%
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows = actual, cols = predicted):")
print(cm)
print()
print(classification_report(y_test, y_pred))
