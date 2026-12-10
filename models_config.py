# -*- coding: utf-8 -*-
"""
models_config.py  -  what to train, and how the data is prepared.

Nothing runs on import, so train_missing.py and evaluate_all.py can both import
from here safely.

Reuses the EXISTING CRCTargetEncoder.py unchanged. The data cleaning mirrors
nids_encoding_analysis.py step for step (that file is a top-level script with no
`if __name__ == "__main__":` guard, so importing it would re-run the whole
analysis and open plots; copying its 5 cleaning lines here avoids touching it).

Portability: a saved pipeline pickles by reference to CRCTargetEncoder and
signed_log1p. To load the .joblib files on another machine, keep
CRCTargetEncoder.py and models_config.py in the same folder (or on PYTHONPATH).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from CRCTargetEncoder import CRCTargetEncoder  # existing file, reused as-is

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # the project still works without it
    HAS_XGB = False

# ------------------------------------------------------------------ paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR                 # folder holding the two UNSW_NB15 csv files
MODELS_DIR = PROJECT_DIR / 'models_saved'
RESULTS_DIR = PROJECT_DIR / 'results'

# ------------------------------------------------------------------ data settings
# Identical to nids_encoding_analysis.py
TARGET = 'label'                       # 0 = normal traffic, 1 = attack
CAT_COLS = ['proto', 'service', 'state']
DROP_COLS = ['id', 'attack_cat']       # id = row number, attack_cat = target leakage
RANDOM_STATE = 42


def load_data(data_dir=DATA_DIR):
    """Load + clean exactly like nids_encoding_analysis.py.
    Returns X_train, y_train, X_test, y_test (RAW features: the encoder lives inside
    the pipelines, so it is fitted on training rows only)."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / 'UNSW_NB15_training-set.csv').drop(columns=DROP_COLS)
    test = pd.read_csv(data_dir / 'UNSW_NB15_testing-set.csv').drop(columns=DROP_COLS)
    train = train.drop_duplicates().reset_index(drop=True)
    test = test.drop_duplicates().reset_index(drop=True)
    return (train.drop(columns=[TARGET]), train[TARGET],
            test.drop(columns=[TARGET]), test[TARGET])


# ------------------------------------------------------------------ pipeline
def signed_log1p(a):
    """log1p that keeps the sign. Tames heavy-tailed features (bytes, load, jitter)."""
    return np.sign(a) * np.log1p(np.abs(a))


def build_pipeline(model, numeric_cols, scale=False):
    """CRC32 target encoder on the 3 categorical columns -> (optional log + scaling)
    -> classifier. One object that takes a RAW dataframe and returns predictions."""
    # One encoder per column, exactly like nids_encoding_analysis.py. (The existing
    # class builds its decoder per column by calling transform(), which only works
    # when the encoder owns a single column.)
    encoders = [(f'cat_{c}', CRCTargetEncoder(cols=[c], smoothing=1, min_samples_leaf=20,
                                              noise_scale=1e-3), [c])
                for c in CAT_COLS]
    prep = ColumnTransformer(encoders + [('num', 'passthrough', list(numeric_cols))])
    steps = [('prep', prep)]
    if scale:  # only models that care about feature scale
        steps += [('log', FunctionTransformer(signed_log1p)),
                  ('scale', StandardScaler())]
    steps.append(('clf', model))
    return Pipeline(steps)


# ------------------------------------------------------------------ models
def get_models(numeric_cols, n_jobs=-1):
    """key -> {'name': display name, 'pipeline': untrained Pipeline}.

    n_jobs=-1 is used wherever the estimator supports it (Random Forest, XGBoost).
    Logistic Regression and Decision Tree are single-threaded in scikit-learn, and
    HistGradientBoosting already uses all cores internally through OpenMP.
    """
    cols = list(numeric_cols)
    models = {
        'logistic_regression': {
            'name': 'Logistic Regression',
            'pipeline': build_pipeline(
                LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
                cols, scale=True)},
        'decision_tree': {
            'name': 'Decision Tree',
            'pipeline': build_pipeline(
                DecisionTreeClassifier(max_depth=15, min_samples_leaf=5,
                                       random_state=RANDOM_STATE), cols)},
        # The existing script only trains a throwaway 50-tree Random Forest that is
        # never saved. This is the saved, full-size version used for the comparison.
        'random_forest': {
            'name': 'Random Forest',
            'pipeline': build_pipeline(
                RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                       n_jobs=n_jobs, random_state=RANDOM_STATE), cols)},
        'hist_gradient_boosting': {
            'name': 'HistGradientBoosting',
            'pipeline': build_pipeline(
                HistGradientBoostingClassifier(learning_rate=0.1, max_iter=300,
                                               random_state=RANDOM_STATE), cols)},
    }
    if HAS_XGB:
        models['xgboost'] = {
            'name': 'XGBoost',
            'pipeline': build_pipeline(
                XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                              eval_metric='logloss', n_jobs=n_jobs,
                              random_state=RANDOM_STATE), cols)}
    return models


# Hyperparameter search spaces, only used by `train_missing.py --tune`
PARAM_SPACES = {
    'logistic_regression': {'clf__C': loguniform(1e-3, 1e2)},
    'decision_tree': {'clf__max_depth': randint(5, 30),
                      'clf__min_samples_leaf': randint(1, 30),
                      'clf__criterion': ['gini', 'entropy']},
    'random_forest': {'clf__n_estimators': randint(100, 400),
                      'clf__max_depth': [None, 15, 25],
                      'clf__min_samples_leaf': randint(1, 8),
                      'clf__max_features': ['sqrt', 'log2', 0.5]},
    'hist_gradient_boosting': {'clf__learning_rate': loguniform(0.02, 0.3),
                               'clf__max_iter': randint(100, 500),
                               'clf__max_depth': [None, 4, 6, 8],
                               'clf__l2_regularization': loguniform(1e-3, 10)},
    'xgboost': {'clf__n_estimators': randint(100, 500),
                'clf__max_depth': randint(3, 10),
                'clf__learning_rate': loguniform(0.02, 0.3),
                'clf__subsample': uniform(0.6, 0.4),
                'clf__colsample_bytree': uniform(0.6, 0.4)},
}
