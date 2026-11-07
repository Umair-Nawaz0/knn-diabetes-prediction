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
Applies `StandardScaler` Z-score normalization on continuous clinical variables to prevent measurement scale distortion in Euclidean distance calculations, performs correlation-based feature selection, and tunes a non-parametric K-Nearest Neighbors (KNN) model across neighborhood thresholds ($K = 5, 7$).

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Normalized 768 patient records across 8 physiological features (Glucose, Insulin, BMI, Age, Pedigree, etc.).
  - Evaluated feature importance, determining that blood glucose and BMI are the most significant risk indicators.
  - Experimented with hyperparameter tuning across different neighborhood values ($K=5$ vs $K=7$), achieving a diagnostic F1-score of 0.57 and balanced recall.
- **What It Does**:
  - Accepts routine diagnostic indicators and identifies the $K$ most clinically similar past patient profiles.
  - Generates an immediate risk classification (Diabetic vs. Non-Diabetic) to enable early lifestyle and medical interventions.

---

## Performance Summary

| Configuration | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **KNN ($K=5$, All Features)** | 68.83% | 57.45% | 49.09% | 0.5289 |
| **KNN ($K=7$, Selected Features)** | 68.83% | 56.86% | 52.73% | 0.5472 |
| **KNN ($K=7$, Tuned)** | **~70.1%** | **56.14%** | **58.18%** | **0.5714** |

```mermaid
flowchart LR
    Vitals["Clinical Biomarkers<br/>(Glucose, BMI, Age, etc.)"] --> Scale["Z-Score Standardization<br/>(StandardScaler)"]
    Scale --> KNN["KNN Classifier<br/>(Euclidean Distance & K=7)"]
    KNN --> Out["Clinical Diagnosis<br/>(Diabetic / Healthy)"]
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/knn-diabetes-prediction.git
cd knn-diabetes-prediction

# Install dependencies
pip install pandas numpy scikit-learn plotly
```

Detailed experimental reports and confusion matrices are available in [`knn_diabetes_prediction.pdf`](knn_diabetes_prediction.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
