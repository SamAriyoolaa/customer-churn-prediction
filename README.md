# Customer Churn Prediction

Predict which telecom customers will cancel next month so a retention team can contact them first.
The model is **optimised for recall**: it is cheaper to send a retention offer to a loyal customer than
to lose a churner.

| | |
|---|---|
| **Task** | Binary classification (churn = 1) |
| **Data** | IBM Telco Customer Churn, 7,043 customers, 26.5% churn |
| **Selected model** | Logistic Regression with class weights (L2, C = 3), threshold 0.36 |
| **Test results** | Recall 0.893, precision 0.449, F2 0.746, ROC-AUC 0.844, PR-AUC 0.650 |

## Contents
- [Dataset](#dataset) · [Repository structure](#repository-structure) · [Setup](#setup) · [How to run](#how-to-run)
- [Method](#method) · [Results](#results) · [Key findings](#key-findings) · [Model selection](#model-selection)
- [Deployment](#deployment) · [Assumptions and limitations](#assumptions-and-limitations) · [Author and licence](#author-and-licence)

## Dataset
- **Source:** IBM sample dataset *Telco Customer Churn*:
  <https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv>
  (the same file is published on Kaggle as [blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)).
- 7,043 rows, 21 columns: demographics, account (tenure, contract, billing, payment, charges) and
  subscribed services; target `Churn` (Yes/No).
- `python -m src.data --download` fetches the file into `data/raw/` and checks its SHA-256.
- `data/sample/` holds a 25-row sample and `example_input.json` (one customer) for quick checks.

## Repository structure
```
customer-churn-prediction/
├── README.md
├── LICENSE                     MIT
├── requirements.txt            pinned versions used for the reported results
├── Makefile                    shortcuts: make data | train | test | predict | notebook
├── pytest.ini
├── .github/workflows/tests.yml CI: runs the unit tests on every push
├── data/
│   ├── raw/                    downloaded data (git-ignored)
│   ├── processed/
│   └── sample/                 example_input.json, telco_sample_25.csv
├── notebooks/
│   └── customer_churn_prediction.ipynb   EDA -> features -> models -> evaluation -> insights (executed)
├── src/
│   ├── config.py               paths, seeds, schema, CV and selection settings, stated assumptions
│   ├── data.py                 download, load, validate, deterministic cleaning
│   ├── features.py             ChurnFeatureEngineer (CLV, contract, service-usage features)
│   ├── preprocessing.py        Pipeline: features -> impute -> [SMOTENC] -> encode/scale -> model
│   ├── models.py               8 model configurations + search spaces, importance helpers
│   ├── train.py                tuning, stratified CV, selection, test evaluation, artifact export
│   └── predict.py              validated single-record scoring (CLI + Python API)
├── models/
│   └── churn_model.joblib      best pipeline + threshold + input schema + metadata
├── reports/
│   ├── metrics_table.csv, cv_fold_metrics.csv, best_params.json, summary.json
│   ├── classification_report.txt, permutation_importance.csv, model_feature_importance.csv
│   └── figures/                EDA, confusion matrices, ROC/PR, threshold, learning curves, importance
└── tests/                      test_features.py, test_preprocessing.py, test_predict.py (34 tests)
```

Shared code (EDA tables and plots, classification metrics, threshold selection and evaluation plots,
seeding, logging and artifact I/O) lives in [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit), a
small package used by all four of my projects and installed by `requirements.txt`.

## Setup
```bash
git clone https://github.com/SamAriyoolaa/customer-churn-prediction.git && cd customer-churn-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Python 3.10 or newer. Results were produced with Python 3.13 and the pinned versions.

## How to run
| Step | Command | Output |
|---|---|---|
| Download data | `python -m src.data --download` | `data/raw/Telco-Customer-Churn.csv` |
| Train and evaluate | `python -m src.train` (about 3 min on 2 cores) | `models/`, `reports/` |
| Smoke run | `python -m src.train --quick` | `reports/quick/` (does not touch the saved model) |
| Unit tests | `pytest -q` | 34 tests; no dataset needed |
| Predict one customer | `python -m src.predict --input data/sample/example_input.json` | JSON with probability and label |
| Notebook | `jupyter notebook notebooks/customer_churn_prediction.ipynb` | full analysis |

## Method
- **Preprocessing inside one Pipeline** (`src/preprocessing.py`), fitted on training folds only:
  feature engineering -> median / most-frequent imputation -> SMOTENC (SMOTE variants only, fit time only)
  -> StandardScaler + one-hot encoding (`handle_unknown="ignore"`) -> model.
- **Missing values:** 11 blank `TotalCharges`, all customers with tenure 0, set to 0 by rule; anything
  else is imputed inside the pipeline.
- **Outliers:** none by the IQR rule (bounded tariffs, tenure capped at 72), so no clipping.
- **Engineered features:** committed contract value (`MonthlyCharges x contract months`), contract length,
  charge drift (current bill vs historical average), number of services, streaming count, charge per
  service, protection bundle, auto-pay flag, fiber-without-tech-support flag, tenure buckets.
  `TotalCharges` is used as historical CLV. A 12-month value-at-risk projection is computed for the
  business analysis only, because it is an exact multiple of `MonthlyCharges` (infinite VIF).
- **Feature selection:** mutual information on the training split; `gender`, `PhoneService` and
  `MultipleLines` (MI < 0.002) are dropped. Remaining structural collinearity (VIF 10-34 for tenure,
  charges and service counts) is handled by regularisation, and interpretation uses permutation importance.
- **Class imbalance:** every algorithm is trained twice, with class weights (`class_weight` /
  `scale_pos_weight`) and with SMOTENC oversampling.
- **Models:** Logistic Regression, Random Forest, XGBoost, HistGradientBoosting (x2 imbalance strategies).
- **Tuning:** Grid / RandomizedSearchCV, stratified 3-fold, scored by average precision (PR-AUC).
- **Threshold and CV:** stratified 5-fold out-of-fold predictions on the training set; the threshold
  maximises F2 (recall weighted 2x). The 20% stratified test set is used once, for reporting.
- **Selection rule:** one-standard-error rule on CV F2: the simplest model within one SE of the best.
- **Seeds:** `RANDOM_STATE = 42` everywhere (splits, CV, models, SMOTENC).

## Results
Cross-validation on the training set (5 folds) and the untouched test set (1,409 customers, 374 churners):

| Model | CV F2 | CV F2 SD | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression (class weights)** (selected) | 0.749 | 0.016 | 0.360 | 0.681 | 0.449 | 0.893 | 0.598 | 0.746 | 0.844 | 0.650 |
| Random Forest (class weights) | 0.748 | 0.013 | 0.323 | 0.687 | 0.454 | 0.885 | 0.600 | 0.744 | 0.846 | 0.658 |
| XGBoost (class weights) | 0.749 | 0.017 | 0.324 | 0.678 | 0.447 | 0.893 | 0.595 | 0.744 | 0.844 | 0.666 |
| HistGradientBoosting (class weights) | 0.744 | 0.011 | 0.279 | 0.642 | 0.420 | 0.909 | 0.574 | 0.737 | 0.843 | 0.666 |
| Logistic Regression (SMOTENC) | 0.743 | 0.010 | 0.219 | 0.637 | 0.417 | 0.922 | 0.574 | 0.742 | 0.836 | 0.639 |
| Random Forest (SMOTENC) | 0.749 | 0.013 | 0.274 | 0.676 | 0.446 | 0.904 | 0.597 | 0.750 | 0.840 | 0.643 |
| XGBoost (SMOTENC) | 0.752 | 0.013 | 0.194 | 0.653 | 0.427 | 0.906 | 0.581 | 0.741 | 0.838 | 0.650 |
| HistGradientBoosting (SMOTENC) | 0.752 | 0.019 | 0.235 | 0.690 | 0.457 | 0.885 | 0.602 | 0.745 | 0.837 | 0.640 |

Figures: `reports/figures/` (confusion matrices, ROC and PR curves, threshold trade-off, learning curves,
permutation importance). Full per-fold metrics: `reports/cv_fold_metrics.csv`.

## Key findings
1. **All eight models perform the same within noise** (CV F2 0.743-0.753, fold SD 0.010-0.019). On this
   data, the decision threshold matters far more than the algorithm or the imbalance technique.
2. **Class weights match SMOTENC** while being simpler and creating no synthetic customers.
3. **Top churn risk factors** (permutation importance, direction from segment churn rates):
   short tenure (52% churn in the first 6 months vs 10% after 4 years); fiber internet (42% vs 19% DSL;
   49% for fiber without tech support); high monthly charges (11% in the cheapest quartile vs 33-37% in
   the top half); low historical spend; month-to-month contracts (43% vs 11% one-year, 3% two-year); no
   online security / tech support.
4. **Learning curves:** the logistic regression has converged (train 0.67 vs validation 0.66 PR-AUC):
   high bias, low variance. Better features, not more rows, would improve it.
5. **Actions:** onboarding programme for months 0-6; discounted 12-month contracts bundled with tech
   support for month-to-month fiber customers; bundle security/support into fiber plans; nudge
   electronic-check payers (46% churn) to automatic payment.

## Model selection
**Logistic Regression with class weights**, threshold 0.36:
- Its CV F2 (0.749) is within one standard error of the best configuration (XGBoost + SMOTENC, 0.753,
  SD 0.013), so the more complex models show no measurable gain.
- On the test set it catches **89% of churners** (334 of 374) with 45% precision; its test F2 (0.746)
  matches its CV estimate.
- It is fast, small and explainable, which matters when retention staff must act on its output.
- **Business check** (assumptions in `config.py`: $50 offer, 30% save rate, 12 months of revenue at risk):
  contacting the 53% of customers above the threshold nets about $51k on the test set, versus $27.5k for
  contacting everyone. The default 0.5 threshold nets slightly more ($51.9k) but misses 33 more churners;
  the recall-first choice is right if a retained customer is worth more than 12 months of revenue.
- **Honest caveat:** PR-AUC is about 0.65, so 55% of contacted customers would not have churned. That is
  acceptable only because an offer is cheap relative to a lost customer.

## Deployment
The saved bundle (`models/churn_model.joblib`) holds the whole Pipeline, the decision threshold and the
input schema (allowed categories and training ranges), so inference applies exactly the training
transformations.

**Command line**
```bash
python -m src.predict --input data/sample/example_input.json
python -m src.predict --json '{"tenure": 8, "MonthlyCharges": 99.65, "Contract": "Month-to-month", "InternetService": "Fiber optic", "TotalCharges": 820.5}'
```
```json
{"prediction": 1, "label": "churns", "probability": 0.908844, "threshold": 0.359938,
 "model": "Logistic Regression (class weights)", "warnings": []}
```
Exit code 0 on success; 1 with a JSON error message on invalid input (missing required field, non-numeric
value, malformed JSON) or a missing/corrupt model file.

**Python (for a batch job or an API endpoint)**
```python
from src.predict import load_model, predict_record
bundle = load_model()                      # load once at start-up
result = predict_record({"tenure": 8, "MonthlyCharges": 99.65, "Contract": "Month-to-month",
                         "InternetService": "Fiber optic"}, bundle)
```
Required fields: `tenure`, `MonthlyCharges`, `Contract`, `InternetService`; others are imputed if absent.
`probability` is a ranking score from a class-weighted model. It is higher than the true churn
probability (weights push scores toward the minority class), so use it to order customers and compare
against the threshold, not as a calibrated percentage.
Unseen categories and out-of-range numbers produce warnings, not failures. To serve over HTTP, wrap
`predict_record` in a FastAPI/Flask handler that loads the bundle once at start-up.

**Retraining:** `python -m src.train` rebuilds the model and every report from scratch, deterministically.

## Assumptions and limitations
- Churn is measured as of one snapshot; the data has no time dimension, so the test split is random,
  not out-of-time. Validate on a later cohort before production use.
- Retention economics in `config.py` are illustrative; replace them with real offer costs and save rates
  and switch `THRESHOLD_OBJECTIVE` to `("cost", cost_fp, cost_fn)`.
- Coefficients of the collinear numeric inputs should not be read as isolated effects.
- The IBM dataset is a public sample and may not reflect any specific company's customer base.

## Author and licence
Built by [SamAriyoolaa](https://github.com/SamAriyoolaa). Released under the MIT License (see
`LICENSE`).

Other projects in this series:
- [Credit card fraud detection](https://github.com/SamAriyoolaa/credit-card-fraud-detection)
- [House price prediction](https://github.com/SamAriyoolaa/house-price-prediction)
- [Loan default prediction](https://github.com/SamAriyoolaa/loan-default-prediction)
- [ml-toolkit](https://github.com/SamAriyoolaa/ml-toolkit): the shared helpers these projects install
