# Diabetes Onset Prediction Using K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Diabetes often remains asymptomatic until severe vascular and renal complications occur, resulting in delayed clinical treatment. Healthcare clinics lack automated, non-invasive screening models to flag high-risk individuals using routine physical biomarkers. This project addresses this by delivering a rapid, distance-based classification model for early diabetes detection.

### How It Solves It
Applies `StandardScaler` Z-score normalization so that no single measurement scale dominates the Euclidean distance, uses correlation analysis to drop the two weakest features (`BloodPressure`, `SkinThickness`), and compares K-Nearest Neighbors models with $K = 3, 5, 7$. The final model is KNN with $K = 5$ on the 6 selected features.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Normalized 768 patient records across 8 physiological features (Glucose, Insulin, BMI, Age, Pedigree, etc.).
  - Evaluated feature importance, determining that blood glucose and BMI are the most significant risk indicators.
  - Compared neighborhood sizes ($K=3, 5, 7$); $K=5$ on the selected features gave the best result: **70.78% accuracy** and an F1-score of **0.587** on the held-out test set (154 patients).
- **What It Does**:
  - Accepts routine diagnostic indicators and identifies the $K$ most clinically similar past patient profiles.
  - Generates an immediate risk classification (Diabetic vs. Non-Diabetic) to enable early lifestyle and medical interventions.

---

## Performance Summary

| Configuration | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| KNN ($K=5$, all 8 features) | 68.83% | 57.45% | 49.09% | 0.5294 |
| **KNN ($K=5$, 6 selected features) - final** | **70.78%** | **59.26%** | **58.18%** | **0.5872** |
| KNN ($K=3$, 6 selected features) | 68.83% | 56.14% | 58.18% | 0.5714 |
| KNN ($K=7$, 6 selected features) | 68.83% | 56.86% | 52.73% | 0.5472 |

Confusion matrix of the final model (rows = actual, columns = predicted; 0 = non-diabetic, 1 = diabetic): `[[77, 22], [23, 32]]`.

All numbers come from the notebook outputs in [`knn_diabetes_prediction.pdf`](knn_diabetes_prediction.pdf) (80/20 split, `random_state=42`).

```mermaid
flowchart LR
    Vitals["Clinical Biomarkers<br/>(Glucose, BMI, Age, etc.)"] --> Scale["Z-Score Standardization<br/>(StandardScaler)"]
    Scale --> Select["Drop BloodPressure &<br/>SkinThickness"]
    Select --> KNN["KNN Classifier<br/>(Euclidean Distance & K=5)"]
    KNN --> Out["Clinical Diagnosis<br/>(Diabetic / Healthy)"]
```

---

## Known Limitations

The results above are reported exactly as the notebook produced them. Some steps of the analysis can make them an unreliable estimate of performance on new data; these are the changes to make when the notebook is next re-run:

- **Zeros used as missing values.** `df.isnull().sum()` reports no missing data, but in this dataset a value of `0` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI` means "not measured" (none of them can really be zero). These zeros are currently treated as real measurements. Replace them with `NaN` and impute (for example with the training-set median) before scaling.
- **Scaler fitted before the train/test split.** `StandardScaler` is fitted on the whole dataset (including the `Outcome` column) before `train_test_split`, so test-set statistics leak into the training features. Split first, then fit the scaler on `X_train` only, e.g. `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))`.
- **Model selection on the test set.** The dropped features and the value of $K$ were chosen by comparing scores on the same test set that is used to report the final result. Choosing them with cross-validation on the training data (`GridSearchCV`) and scoring the test set once would give an unbiased estimate.

---

## Quick Start

This repository holds the write-up of the analysis: the executed notebook is exported to [`knn_diabetes_prediction.pdf`](knn_diabetes_prediction.pdf), with every code cell and its output. The notebook file and the dataset are not included.

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/knn-diabetes-prediction.git
cd knn-diabetes-prediction

# Create a virtual environment and install the dependencies (pandas, NumPy, scikit-learn and Plotly)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To reproduce the results, copy the code cells from the PDF into a notebook and point the `pd.read_csv(...)` call (a local `Downloads` path in the original) at your copy of `diabetes.csv`. It is the Pima Indians Diabetes dataset (768 rows, 8 features plus `Outcome`), available on Kaggle as [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
