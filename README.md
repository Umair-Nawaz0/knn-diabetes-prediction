# Diabetes Prediction Using K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A binary-classification exercise: predict diabetes outcome from routine
diagnostic measurements (Pima Indians Diabetes dataset) using a
K-Nearest Neighbors classifier in a leakage-free scikit-learn pipeline.

> **Methodology fix:** an earlier version of this notebook treated
> impossible 0 values as real measurements, fitted the scaler on the whole
> dataset before splitting, and chose K and the feature set by test-set
> score. The code has been fixed and re-run; the original exact
> transcription from the PDF export is preserved in the git history
> (commit *"Add notebook and script transcribed exactly from PDF"*), and the
> PDF itself is still in this repo.
>
> **Data caveat:** the original Kaggle copy of the dataset is no longer
> downloadable (see Dataset below). The "after" metrics were produced on a
> **substitute copy** of the same 768-row Pima dataset obtained from OpenML
> (sourced from UCI) — they are clearly labelled as such and are **not**
> metrics on the original Kaggle file.

## Dataset

- **Originally:** Kaggle `uciml/pima-indians-diabetes-database` —
  `diabetes.csv`, 768 rows, 8 features + target `Outcome`. That Kaggle page
  now returns 404, so the exact file originally used cannot be re-downloaded.
- **Substitute used for the re-run:** the same underlying Pima Indians
  Diabetes dataset (768 records, same schema) from
  [OpenML](https://www.openml.org/d/37) (`fetch_openml(name="diabetes",
  version=1)`), which sources it from the
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/34/diabetes).
  Columns were renamed to `Pregnancies, Glucose, BloodPressure,
  SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`.
- The raw CSV is not committed. To run the project, obtain the dataset from
  UCI/OpenML as described in [`data/README.md`](data/README.md) and save it
  as `data/diabetes.csv`.

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/knn-diabetes-prediction.git
cd knn-diabetes-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# place diabetes.csv in data/ (see above), then either:
jupyter notebook knn-diabetes-prediction.ipynb
# or run the identical script version:
python knn-diabetes-prediction.py
```

## Methodology

1. **Zeros as missing.** 0 is physiologically impossible for `Glucose`
   (5 zeros), `BloodPressure` (35), `SkinThickness` (227), `Insulin` (374)
   and `BMI` (11); in this dataset it means "not measured". Those zeros are
   converted to `NaN`. (0 is valid for `Pregnancies` and is left alone.)
2. **Split first.** 80/20 train/test split (`random_state=42`, the same split
   as the original notebook): 614 train / 154 test. Nothing is fitted before
   the split, and the target column is never scaled.
3. **Pipeline, fitted on training data only:** median imputation →
   `StandardScaler` → `KNeighborsClassifier`. Scaling matters for KNN so no
   single measurement's units dominate the Euclidean distance.
4. **Model selection by cross-validation, not test score.** 5-fold
   stratified CV on the training set compares two feature sets (all 8
   features vs the original's 6, dropping `BloodPressure`/`SkinThickness`)
   across K ∈ {3, 5, 7, 9, 11, 13, 15}, refitting imputation and scaling
   inside every fold. CV selected **all 8 features with K = 13**
   (CV accuracy 0.7785 ± 0.0149) — notably, dropping the two features did
   *not* help once selection was done honestly.
5. **Evaluation:** the held-out test set is scored once with the selected
   configuration.

### What was wrong before

- `df.isnull().sum()` found no missing values, so the data was declared
  "clean" — but the zeros above are missing values in disguise, and they
  were fed to the model as real (extreme) measurements.
- `StandardScaler` was fitted on the **entire dataset, including the
  `Outcome` column**, before `train_test_split`, leaking test-set
  statistics into the training features.
- The dropped features and K = 5 were chosen by comparing scores on the
  **same test set** used to report the final result, which optimistically
  biases the reported accuracy.

## Results (honest, before vs after)

| | Before (original Kaggle file, leaky) | After (substitute OpenML/UCI copy) |
| :--- | :---: | :---: |
| Configuration | K = 5, 6 features | K = 13, all 8 features (chosen by CV) |
| Test accuracy | 0.7078 | **0.7532** |
| Test precision | 0.5926 | 0.6667 |
| Test recall | 0.5818 | 0.6182 |
| Test F1 | 0.5872 | 0.6415 |
| Confusion matrix | `[[77, 22], [23, 32]]` | `[[82, 17], [21, 34]]` |
| CV accuracy (train) | not computed | 0.7785 ± 0.0149 |

Read this table with the caveat above: the two columns were measured on
different copies of the dataset (same underlying 768 records and schema, but
the original Kaggle file could not be re-obtained to verify byte-for-byte
identity), and the "before" number was itself selected on the test set. The
fair summary is that fixing the zero-as-missing handling, the scaler leakage
and the test-set model selection did not hurt performance — the honest CV
estimate is ≈ 0.78 accuracy — rather than that accuracy "improved by
4.5 points".

## Limitations

- The Pima dataset is small (768 records), decades old, and drawn from a
  specific population (adult women of Pima Indian heritage); a model fitted
  on it does not generalise to other populations and must not be used for
  clinical screening or diagnosis.
- Missingness is heavy for `Insulin` (374/768 ≈ 49%) and `SkinThickness`
  (227/768 ≈ 30%); median imputation is a crude fix and may distort
  distances. Dropping `Insulin`, or model-based imputation, are reasonable
  alternatives not explored here.
- KNN gives no feature-importance or calibrated probabilities, and its
  decision depends entirely on the chosen scaling/imputation.
- Accuracy is a blunt metric for an imbalanced outcome (34.9% positive);
  recall for the diabetic class (0.62 on the test split) is the weaker
  number and the one that would matter most in any screening context.
- A single 80/20 test split is noisy; quote the CV estimate alongside the
  test score.

## Repository contents

- `knn-diabetes-prediction.ipynb` — executed notebook
- `knn-diabetes-prediction.py` — same code as a script
- `knn_diabetes_prediction.pdf` — PDF export of the original notebook
  (pre-fix)
- `data/README.md` — dataset source and download instructions
- `requirements.txt`, `LICENSE` (MIT)

## Author

**Sardar Umair Nawaz Khan**
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
