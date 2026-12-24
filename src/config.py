"""Project configuration: paths, seeds, schema, CV and model-selection settings.

Assumptions (stated once, used everywhere):
* Churn = 1 means the customer left in the last month (IBM Telco `Churn == "Yes"`).
* The business goal is to catch churners for a retention campaign. Missing a churner
  (false negative) loses the customer's future revenue; contacting a loyal customer
  (false positive) costs a retention offer. We therefore optimise for recall, using the
  F2 score (recall weighted twice as much as precision) to choose the decision threshold
  and the final model, rather than raw recall, which a "flag everyone" model maximises.
* Hyperparameters are tuned for ranking quality (average precision / PR-AUC), which is
  threshold-free; the threshold is then chosen on out-of-fold predictions only.
"""
from pathlib import Path

PROJECT_NAME = "customer-churn"
RANDOM_STATE = 42
N_JOBS = 2

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
RAW_DATA = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "Churn"
ID_COLUMN = "customerID"
CLASS_LABELS = ("stays", "churns")

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
# Fields a prediction cannot be made without (others are imputed if absent).
REQUIRED_FIELDS = ["tenure", "MonthlyCharges", "Contract", "InternetService"]
IGNORED_INPUT_FIELDS = [ID_COLUMN]

# Feature selection (justified in the notebook, section 3, using the training split only):
#   gender, PhoneService and MultipleLines have mutual information with churn below 0.002 nats
#   (the next-weakest feature is ~0.006), and phone service is already counted in num_services.
#   They are dropped from the model inputs. They may still be supplied at prediction time.
DROP_FEATURES = ["gender", "PhoneService", "MultipleLines"]

TEST_SIZE = 0.20
CV_FOLDS = 5            # stratified K-fold for model comparison and threshold selection
TUNE_FOLDS = 3          # stratified K-fold inside the hyperparameter search
TUNE_MAX_ROWS = None    # use the full training set (small dataset)
CV_MAX_ROWS = None
LEARNING_CURVE_MAX_ROWS = None
PERMUTATION_MAX_ROWS = None

TUNING_SCORING = "average_precision"
PRIMARY_METRIC = "f2"
THRESHOLD_OBJECTIVE = "f2"
LEARNING_CURVE_SCORING = "average_precision"  # threshold-free, for bias/variance diagnosis
IMPORTANCE_SCORING = "average_precision"
BASELINE_MODEL = "Logistic Regression (class weights)"
SELECTION_RULE = "one_se"  # simplest model within one standard error of the best CV score

# Retention economics used for the business view (assumptions, adjust to your company):
RETENTION_OFFER_COST = 50.0     # cost of an offer sent to a customer (paid whether or not they would churn)
OFFER_SUCCESS_RATE = 0.30       # share of contacted true churners who are saved
