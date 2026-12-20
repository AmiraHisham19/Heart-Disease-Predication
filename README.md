# 🫀 Heart Disease Risk Predictor
![dataset-cover](visuals/dataset-cover.jpeg)
## Why Early Detection Matters

- Cardiovascular diseases are the leading cause of death globally, responsible for **32% of all deaths**.
- Predictive models can flag high-risk individuals enabling timely intervention and clinical decision support.

---

## Project Overview

A Flask app that estimates the likelihood of heart disease from 12 clinical measurements. The model is a logistic regression trained on a clinical dataset of 302 patients (Kaggle *Heart Attack Analysis & Prediction*). It was compared against KNN, Random Forest, XGBoost and neural networks, evaluated on a held-out test set and with repeated cross-validation, and explained with SHAP.
Structured tabular dataset with key patient features:

- **Numerical variables**: age, resting blood pressure, cholesterol, chest pain type, etc.
- **Target**: binary classification (presence or absence of heart attack)

---

## Highlights
 
- **Fair model comparison:** six models (KNN, Logistic Regression, Random Forest, XGBoost and two neural networks) scored on one identical held-out test set, with repeated cross-validation as a robustness check.
- **Verified data:** every column's coding was checked and missing-value codes were handled before modeling.
- **Explainable:** SHAP shows which measurements drive each prediction.
- **Tested:** pytest tests for the data, the input checks, the model and the training script, run on every push with GitHub Actions.
---

## Results

The models were compared in two complementary ways. A single held-out test set puts every model on exactly the same patients. Repeated cross-validation is steadier, because it uses all 302 patients and 50 test folds instead of 61 patients. Disease is the positive class in both.

1. Held-out test set (6 models)

Every model was trained on the same training split (241 patients) and scored on the same 61 patients never used for fitting.
| Model | Train Acc | Test Acc | Precision | Recall | Specificity | F1 | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| KNN | 87.14 | 73.77 | 71.43 | 71.43 | 75.76 | 71.43 | 20 | 8 | 8 | 25 |
| **Logistic Regression** | 82.57 | 81.97 | 79.31 | 82.14 | 81.82 | 80.70 | 23 | 5 | 6 | 27 |
| Simple neural network | 81.77 | 85.25 | 85.19 | 82.14 | 87.88 | 83.64 | 23 | 5 | 4 | 29 |
| Regularized neural network (L2) | 83.85 | 85.25 | 82.76 | 85.71 | 84.85 | 84.21 | 24 | 4 | 5 | 28 |
| Random Forest | 84.23 | 83.61 | 80.00 | 85.71 | 81.82 | 82.76 | 24 | 4 | 6 | 27 |
| XGBoost | 84.65 | 75.41 | 72.41 | 75.00 | 75.76 | 73.68 | 21 | 7 | 8 | 25 |

- The two neural networks and the Random Forest score 2 to 3.5 F1 points above logistic regression, which is one or two patients out of 61.
- KNN and XGBoost are clearly behind and show the largest train-to-test gaps (KNN 87.14 vs 73.77, XGBoost 84.65 vs 75.41).

### 2. Repeated cross-validation (4 models)
 
5-fold stratified cross-validation repeated 10 times on all 302 patients (50 test folds per model, identical folds for every model).

| Model | Accuracy | Precision | Recall | Specificity | F1 | F1 spread ± | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **81.7** | 82.0 | **77.4** | 85.3 | **79.3** | 6.1 | **0.900** |
| Random Forest | 81.2 | 83.8 | 73.3 | 87.8 | 78.0 | 6.0 | 0.895 |
| XGBoost | 79.5 | 80.7 | 73.3 | 84.8 | 76.6 | 5.8 | 0.880 |
| KNN | 80.0 | 81.9 | 73.0 | 85.9 | 76.8 | 6.4 | 0.878 |

### Decision threshold
 
The tables above use the default cut-off: a patient is labeled "disease" when the estimated probability is 50% or more. For a risk tool, missing a patient with disease is costlier than a false alarm, so the app uses a lower cut-off of **35%**.
 
The cut-off was chosen from out-of-fold predictions on all 302 patients (5-fold cross-validation, 10 shuffles, results pooled):
 
| Threshold | Recall | Specificity | Precision |
|---|---|---|---|
| 0.20 | 95.5 | 54.9 | 64.0 |
| 0.25 | 93.3 | 63.2 | 68.1 |
| 0.30 | 90.8 | 70.4 | 72.1 |
| **0.35 (used by the app)** | **87.6** | **76.4** | **75.8** |
| 0.40 | 83.0 | 79.7 | 77.5 |
| 0.45 | 80.6 | 82.1 | 79.1 |
| 0.50 (default) | 77.4 | 85.2 | 81.5 |
| 0.55 | 73.5 | 88.7 | 84.5 |
| 0.60 | 69.4 | 91.0 | 86.6 |
 
For every 100 typical patients (about 46 with disease), moving from 50% to 35% catches about 5 more patients with disease (35 to 40 caught, 10 to 6 missed) and flags about 5 more healthy patients (8 to 13 false alarms).
 
### Why Logistic Regression was chosen
- **Held-out set:** the neural networks and the Random Forest score higher by one or two patients out of 61, a difference that cannot be told apart from chance.
- **Cross-validation:** logistic regression has the best average recall (87.6) and ROC-AUC (0.900). The Random Forest has the best precision and specificity.
- **Recall matters most for a risk tool.** Missing a patient with disease is costlier than a false alarm, and logistic regression misses fewer on average 
- **Simplicity and explainability:** one scaler and one linear model, explained directly through its coefficients and SHAP values, and easy to deploy.

## What drives the prediction
 
Mean absolute SHAP value per feature:
 
| Feature | Mean \|SHAP\| | Effect on risk |
|---|---|---|
| Major vessels colored by fluoroscopy (`caa`) | 0.64 | More vessels raises risk |
| Sex (`sex`) | 0.49 | Male raises risk |
| Exercise-induced angina (`exng`) | 0.49 | Yes raises risk |
| Thallium test (`thall`) | 0.47 | Reversible defect raises risk |
| Max heart rate (`thalachh`) | 0.33 | Higher lowers risk |
| ST slope (`slp`) | 0.27 | Upsloping lowers risk |
| ST depression (`oldpeak`) | 0.24 | Higher raises risk |
| Others (blood sugar, resting BP, age, cholesterol, resting ECG) | 0.15 or less | Minor |


## Data
 
Kaggle *Heart Attack Analysis & Prediction*: 303 rows, 1 duplicate removed, **302 patients** (138 with disease). The task is predicting **presence of heart disease**
- **Target:** `disease = 1` is built from the `output` column (`output == 0`).
- **Missing values** (`caa = 4`, `thall = 0`, 6 rows) were replaced with the most common value.
- **Chest pain type feature (`cp`) was excluded.** Asymptomatic patients have the highest disease rate (about 73%) because every patient was referred for cardiac testing. It is a selection effect, and it made the app give higher risk to people without symptoms. Dropping it cost almost nothing (ROC-AUC 0.907 to 0.890 in a Random Forest test).

## Model
 
`StandardScaler` + `LogisticRegression(C=0.1)` in one scikit-learn pipeline, trained on the 241-patient training split. `C=0.1` gives the same accuracy as a stronger penalty but predicted probabilities spanning 0.02 to 1.0 instead of 0.39 to 0.63, which matters because the app displays the probability.

## Project structure
 
```
├── Data/heart.csv                  # dataset
├── notebooks/                      # exploration: checks, plots, model comparison, SHAP
├── src/heart_disease/
│   ├── config.py                   # paths, features, allowed values, settings
│   ├── data.py                     # load, clean, build the disease = 1 target
│   ├── train.py                    # compare models, fit, test, save model and reports
│   └── predict.py                  # input validation and risk estimate
├── app.py                          # Flask app
├── templates/  static/             # web pages and styling
├── models/                         # saved pipeline and feature list
├── reports/                        # figures, metrics.json, model_comparison.csv
├── tests/                          # pytest
├── MODEL_CARD.md                   # intended use, performance, limitations
└── requirements.txt
```
 
## Quick start
 
```bash
pip install -r requirements.txt     # scikit-learn==1.6.1 must match the saved model
python app.py                       # open http://127.0.0.1:5000
python -m pytest                    # run the tests
cd src && python -m heart_disease.train    # retrain and rebuild the reports
```
 
Estimate one patient from the command line:
 
```bash
cd src && python -m heart_disease.predict --json '{"age": 62, "sex": 1, "trtbps": 150, "chol": 280, "fbs": 1, "restecg": 0, "thalachh": 110, "exng": 1, "oldpeak": 3.0, "slp": 1, "caa": 3, "thall": 3}'
```
 
## Limitations
 
- Only 302 patients from one referred-patient cohort, so results will not transfer to the general population.

## Technical Stack

 **Machine Learning:** Classification algorithms, hyperparameter tuning

 **Data Preprocessing:** Cleaning, normalization, outlier detection, feature engineering

 **Model Evaluation:** Cross-validation, bias-variance tradeoff, confusion matrices

**Python Libraries:** scikit-learn, XGBoost, Tensorflow,pandas, numpy, matplotlib, seaborn

**Healthcare Domain:** Understanding clinical metrics, interpreting medical features, 
                         prioritizing recall for patient safety

**Statistical Analysis:** Z-scores, correlation analysis

## Author
Amira Hisham – Pharmacist & Healthcare Data scientist
This project is part of my healthcare Data science portfolio. I’m passionate about bridging clinical insight with Machine learning to improve patient outcomes.
