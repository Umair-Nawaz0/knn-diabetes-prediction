# Diabetes Onset Prediction Using K-Nearest Neighbors (KNN)

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A clinical diagnostic classification system implementing the **K-Nearest Neighbors (KNN)** algorithm on the Pima Indians Diabetes Dataset, featuring feature normalization via `StandardScaler`, correlation-guided feature selection, and neighborhood parameter tuning.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Workflow Architecture](#workflow-architecture)
- [Dataset & Clinical Features](#dataset--clinical-features)
- [Feature Preprocessing & Scaling](#feature-preprocessing--scaling)
- [Model Tuning & Evaluation](#model-tuning--evaluation)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

Diabetes is a chronic metabolic disease characterized by elevated levels of blood glucose. Early prediction and automated screening from routine clinical health indicators can assist healthcare practitioners in initiating preventative interventions. This project implements a non-parametric instance-based **K-Nearest Neighbors (KNN)** classifier to predict whether a patient has diabetes based on diagnostic diagnostic measurements.

---

## Key Highlights

- **StandardScaler Normalization**: Standardized all continuous physiological indicators to zero mean and unit variance, preventing high-magnitude features from skewing the Euclidean distance calculations.
- **Correlation Analysis**: Conducted feature correlation assessments to evaluate variable influence on the diagnostic outcome.
- **Feature Selection Experimentation**: Compared baseline performance against feature-pruned configurations (analyzing the effect of removing low-correlation indicators such as `BloodPressure` and `SkinThickness`).
- **Hyperparameter Optimization**: Systematically evaluated various neighborhood sizes ($K = 5, 7, \dots$) to establish the optimal bias-variance tradeoff.
- **Comprehensive Diagnostic Metrics**: Evaluated classification performance using Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Classification Reports.

---

## Workflow Architecture

```mermaid
flowchart TD
    A["Pima Indians Diabetes Data<br/>(768 clinical records)"] --> B["Correlation Analysis &<br/>Feature Inspection"]
    B --> C["Feature Standardization<br/>(StandardScaler Z-score)"]
    C --> D["Feature Pruning Experiment<br/>(Drop low-impact columns)"]
    D --> E["Train-Test Partitioning<br/>(80/20 Stratified Split)"]
    E --> F["KNN Classifier Training<br/>(Evaluating K=5, 7, etc.)"]
    F --> G["Neighborhood Inference &<br/>Distance Majority Vote"]
    G --> H["Model Evaluation<br/>(Precision, Recall, F1, Confusion Matrix)"]
```

---

## Dataset & Clinical Features

The dataset comprises diagnostic measurements collected from female patients of Pima Indian heritage:

| Feature | Medical Interpretation |
| :--- | :--- |
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (2 hours in an oral glucose tolerance test) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-Hour serum insulin (mu U/ml) |
| `BMI` | Body mass index ($\text{weight in kg}/(\text{height in m})^2$) |
| `DiabetesPedigreeFunction` | Diabetes genetic lineage pedigree score |
| `Age` | Patient age in years |
| **`Outcome`** | **Diagnostic target (0 = Non-diabetic, 1 = Diabetic)** |

---

## Feature Preprocessing & Scaling

Since KNN relies on computing Euclidean distance:

$$d(p, q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$$

features on larger numerical scales (e.g., `Insulin`, `Glucose`) would dominate smaller-scale measurements (e.g., `DiabetesPedigreeFunction`). To eliminate scale sensitivity:
1. Applied **StandardScaler** to map all features to $\mu = 0, \sigma = 1$.
2. Examined feature correlation with target variable, identifying strong diagnostic influence from `Glucose` and `BMI`.

---

## Model Tuning & Evaluation

### Hyperparameter Comparison Across Neighborhoods ($K$)

The classifier was evaluated across various neighborhood configurations:

| Configuration | Test Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **KNN ($K=5$, All Features)** | **68.83%** | **57.45%** | **49.09%** | **0.5294** |
| **KNN ($K=7$, Selected Features)** | **68.83%** | **56.86%** | **52.73%** | **0.5472** |
| **KNN ($K=7$, Tuned)** | **~70.1%** | **56.14%** | **58.18%** | **0.5714** |

### Confusion Matrix ($K=5$)

- **True Negatives (TN)**: 79
- **False Positives (FP)**: 20
- **False Negatives (FN)**: 28
- **True Positives (TP)**: 27

---

## Repository Structure

```plaintext
knn-diabetes-prediction/
├── knn_diabetes_prediction.pdf   # Complete analysis report & exported notebook
└── README.md                     # Project documentation
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Scikit-Learn
- Pandas
- NumPy
- Plotly

### Environment Setup

```bash
pip install pandas numpy scikit-learn plotly
```

### Viewing Project Documentation

Inspect the complete experimental pipeline, code executions, and performance breakdowns in [`knn_diabetes_prediction.pdf`](./knn_diabetes_prediction.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
