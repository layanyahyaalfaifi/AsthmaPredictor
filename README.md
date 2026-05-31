# Asthma Disease Predictor

A machine learning system for predicting asthma diagnosis in patients using health records and environmental factors. Compares Logistic Regression and Random Forest classifiers, with class imbalance handled via SMOTE oversampling.

---

## Results

### Random Forest (best model)

| Metric | No Asthma | Asthma | Overall |
|---|---|---|---|
| Accuracy | — | — | **96.26%** |
| Precision | 0.96 | 0.96 | 0.96 |
| Recall | 0.96 | 0.96 | 0.96 |
| F1-score | 0.96 | 0.96 | 0.96 |

Best cross-validation accuracy (GridSearchCV): **95.09%**

Best hyperparameters:
- `n_estimators`: 100
- `max_depth`: None
- `min_samples_split`: 2
- `max_features`: sqrt

### Logistic Regression (baseline)

| Metric | No Asthma | Asthma | Overall |
|---|---|---|---|
| Accuracy | — | — | **85.24%** |
| Precision | 0.86 | 0.84 | 0.85 |
| Recall | 0.84 | 0.87 | 0.85 |
| F1-score | 0.85 | 0.85 | 0.85 |

Best hyperparameters: `C=1`, `solver=liblinear`

**Why Random Forest?** It outperformed Logistic Regression by ~11% in accuracy (96.26% vs 85.24%), with consistently higher precision, recall, and F1 across both classes — making it the model chosen for deployment.

---

## Dataset

**Asthma Disease Dataset** — 2,392 patients, 29 features covering health records, environmental exposure, and medical history.

| Stat | Value |
|---|---|
| Rows | 2,392 |
| Features | 27 (after dropping PatientID, DoctorInCharge) |
| Target | `Diagnosis` (0 = No Asthma, 1 = Asthma) |
| Class distribution (original) | 2,268 (95%) No Asthma / 124 (5%) Asthma |
| Class distribution (after SMOTE) | 50% / 50% |

The dataset was heavily imbalanced (95% no asthma). **SMOTE** was applied to oversample the minority class before training to prevent the model from being biased toward the majority class.

---

## Pipeline

1. Load and explore dataset
2. Remove duplicates and irrelevant columns
3. Apply **SMOTE** to balance class distribution
4. Split: 80% train / 20% test
5. Train **Logistic Regression** and **Random Forest** with **GridSearchCV** (5-fold CV)
6. Evaluate using accuracy, precision, recall, F1-score

---

## Limitations

- **Dataset size** — 2,392 patients is relatively small for a clinical prediction model; larger datasets would improve generalizability
- **English/structured data only** — no support for unstructured clinical notes or non-English records
- **Static model** — does not update with new patient data without full retraining
- **SMOTE limitations** — synthetic oversampling may introduce noise; real-world asthma cases may differ from generated samples
- **No external validation** — model evaluated on a single dataset split, not validated on an independent clinical dataset

---

## Setup

```bash
pip install pandas numpy scikit-learn imbalanced-learn seaborn matplotlib
jupyter notebook asthma_predictor.ipynb
```

---

## Tech Stack

- **Models:** Logistic Regression, Random Forest
- **Tuning:** GridSearchCV (5-fold cross-validation)
- **Balancing:** SMOTE (imbalanced-learn)
- **Evaluation:** Accuracy, Precision, Recall, F1-score
- **Libraries:** scikit-learn, pandas, numpy, seaborn, matplotlib
