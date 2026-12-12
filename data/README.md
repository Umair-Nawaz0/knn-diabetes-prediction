# Dataset

**Pima Indians Diabetes** — originally obtained from Kaggle
(`uciml/pima-indians-diabetes-database`).

- Expected file: `diabetes.csv` (768 rows, 8 features + target `Outcome`).
- The original Kaggle dataset page is no longer available (returns 404), so the
  exact Kaggle copy used for the original version of this project could not be
  re-downloaded.
- The fixed version in this repo was executed on a **substitute copy** of the
  same underlying 768-row Pima dataset obtained from OpenML
  (`fetch_openml(name="diabetes", version=1)`, which sources it from the UCI
  Machine Learning Repository: https://archive.ics.uci.edu/dataset/34/diabetes).
  Metrics reported in the main README are on that substitute copy, not on the
  original Kaggle file.
- To run the project, download the dataset from UCI/OpenML, save it as
  `data/diabetes.csv` with the columns
  `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
  DiabetesPedigreeFunction, Age, Outcome`, and note that this is an alternative
  copy of the dataset, not the original Kaggle download.
- The raw CSV is git-ignored and is not committed to this repository.
