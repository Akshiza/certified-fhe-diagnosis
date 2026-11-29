"""Tabular dataset loading, preprocessing and logistic-regression fitting.

Every tabular dataset follows the same methodology:
80/20 stratified split (seed 42), train-only statistics, standardization,
clipping to [-4, 4], and class-balanced logistic regression with C chosen by
stratified 5-fold cross-validated ROC AUC over the same grid.

Dataset-specific cleaning (sources and checksums in README.md):

* heart_failure  11 features, ``time`` excluded, log1p on two skewed features
                 (the Heart Failure pipeline of the earlier inference study).
* pima           zeros in glucose, blood pressure, skin thickness, insulin and
                 BMI are treated as missing and imputed with the TRAINING-split
                 median. No log transform.
* cleveland      the 6 rows containing '?' are DROPPED before splitting (297
                 rows remain); categorical codes cp, restecg, slope, thal are
                 one-hot encoded over their fixed documented categories; target
                 binarized as num > 0. No log transform.
* wdbc           ID dropped, 30 numeric features, M = 1. No log transform.

"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
SEED = 42
TEST_SIZE = 0.2
CLIP = 4.0
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3]
DATASETS = ("heart_failure", "pima", "cleveland", "wdbc")

HF_FEATURES = ["age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
               "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex",
               "smoking"]
PIMA_COLUMNS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi",
                "diabetes_pedigree", "age", "outcome"]
PIMA_ZERO_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
CLEVELAND_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
                     "exang", "oldpeak", "slope", "ca", "thal", "num"]
CLEVELAND_CATEGORIES = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2], "slope": [1, 2, 3],
                        "thal": [3, 6, 7]}


@dataclass(frozen=True)
class Raw:
    x: np.ndarray                  # float, NaN marks a missing value
    y: np.ndarray                  # int 0/1
    features: tuple[str, ...]
    log1p: tuple[str, ...]
    cleaning: str


@dataclass(frozen=True)
class Prepared:
    name: str
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    features: tuple[str, ...]
    impute_median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    n_clipped: int
    cleaning: str


@dataclass(frozen=True)
class Fitted:
    w: np.ndarray
    b: float
    C: float
    cv_auc: float


def load_raw(name: str, data_dir: Path = DATA) -> Raw:
    """Read one dataset from ``data_dir`` and apply dataset-specific cleaning."""
    if name == "heart_failure":
        df = pd.read_csv(data_dir / "Heart_failure_clinical_records_dataset.csv")
        return Raw(df[HF_FEATURES].to_numpy(float), df["DEATH_EVENT"].to_numpy(int),
                   tuple(HF_FEATURES), ("creatinine_phosphokinase", "serum_creatinine"),
                   "time excluded; log1p on creatinine_phosphokinase and serum_creatinine")
    if name == "pima":
        df = pd.read_csv(data_dir / "pima-indians-diabetes.csv", header=None, names=PIMA_COLUMNS)
        features = PIMA_COLUMNS[:-1]
        x = df[features].astype(float)
        for col in PIMA_ZERO_MISSING:
            x.loc[x[col] == 0, col] = np.nan
        return Raw(x.to_numpy(), df["outcome"].to_numpy(int), tuple(features), (),
                   "zeros in " + ", ".join(PIMA_ZERO_MISSING)
                   + " treated as missing; training-split median imputation")
    if name == "cleveland":
        df = pd.read_csv(data_dir / "processed.cleveland.data", header=None,
                         names=CLEVELAND_COLUMNS, na_values="?")
        n_before = len(df)
        df = df.dropna().reset_index(drop=True)
        cols, features = [], []
        for c in CLEVELAND_COLUMNS[:-1]:
            if c in CLEVELAND_CATEGORIES:
                for v in CLEVELAND_CATEGORIES[c]:
                    cols.append((df[c] == v).astype(float).to_numpy())
                    features.append(f"{c}={v}")
            else:
                cols.append(df[c].astype(float).to_numpy())
                features.append(c)
        return Raw(np.stack(cols, axis=1), (df["num"] > 0).to_numpy(int), tuple(features), (),
                   f"{n_before - len(df)} rows with '?' dropped ({len(df)} remain); "
                   "cp/restecg/slope/thal one-hot over fixed categories; target num > 0")
    if name == "wdbc":
        df = pd.read_csv(data_dir / "wdbc.data", header=None)
        return Raw(df.iloc[:, 2:].to_numpy(float), (df.iloc[:, 1] == "M").to_numpy(int),
                   tuple(f"feature_{i + 1}" for i in range(30)), (), "ID dropped; M = 1")
    raise ValueError(f"unknown dataset {name!r}")


def prepare(name: str, seed: int = SEED, data_dir: Path = DATA, raw: Raw | None = None) -> Prepared:
    """Split, then impute -> log1p -> standardize -> clip using training statistics only."""
    raw = load_raw(name, data_dir) if raw is None else raw
    idx_tr, idx_te = train_test_split(np.arange(len(raw.y)), test_size=TEST_SIZE,
                                      stratify=raw.y, random_state=seed)
    x = raw.x.copy()
    median = np.nanmedian(x[idx_tr], axis=0)
    median = np.where(np.isnan(median), 0.0, median)
    rows, cols = np.where(np.isnan(x))
    x[rows, cols] = median[cols]
    log_cols = [raw.features.index(c) for c in raw.log1p]
    x[:, log_cols] = np.log1p(x[:, log_cols])
    mean = x[idx_tr].mean(axis=0)
    scale = x[idx_tr].std(axis=0)
    scale[scale == 0] = 1.0
    standardized = (x - mean) / scale
    n_clipped = int((np.abs(standardized) > CLIP).sum())
    xs = np.clip(standardized, -CLIP, CLIP)
    return Prepared(name, xs[idx_tr], xs[idx_te], raw.y[idx_tr], raw.y[idx_te], raw.features,
                    median, mean, scale, n_clipped, raw.cleaning)


def fit(p: Prepared, seed: int = SEED) -> Fitted:
    """Class-balanced logistic regression, C by stratified 5-fold cross-validated ROC AUC."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    search = GridSearchCV(LogisticRegression(class_weight="balanced", max_iter=10000),
                          {"C": C_GRID}, scoring="roc_auc", cv=cv).fit(p.x_train, p.y_train)
    m = search.best_estimator_
    return Fitted(m.coef_.ravel().copy(), float(m.intercept_[0]), float(search.best_params_["C"]),
                  float(search.best_score_))
