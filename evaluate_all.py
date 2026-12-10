# -*- coding: utf-8 -*-
"""
evaluate_all.py  -  load every pipeline in models_saved/ and score it on the official
UNSW-NB15 test set.

Writes
    results/model_comparison.csv            one row per model
    results/confusion_matrix_<model>.png    one confusion matrix per model

Metrics (attack = positive class):
    accuracy, macro_f1 (average of the F1 of both classes), precision, recall
    (attack detection rate), fpr (false alarm rate = FP / (FP + TN)), roc_auc,
    plus size_mb and ms_per_1k_rows so you can say which model suits the laptop demo.

Run:  python evaluate_all.py
"""
import argparse
import time

import joblib
import matplotlib
matplotlib.use('Agg')                       # save PNGs, never open windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import models_config as cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', default=str(cfg.DATA_DIR))
    args = p.parse_args()

    files = sorted(cfg.MODELS_DIR.glob('*.joblib'))
    if not files:
        raise SystemExit('No models found in models_saved/. Run train_missing.py first.')
    cfg.RESULTS_DIR.mkdir(exist_ok=True)

    _, _, X_test, y_test = cfg.load_data(args.data_dir)
    print(f'test rows: {len(X_test)}   attack rate: {y_test.mean():.3f}\n')

    rows = []
    for f in files:
        key = f.stem
        model = joblib.load(f)
        t0 = time.time()
        pred = model.predict(X_test)
        ms_per_1k = (time.time() - t0) / len(X_test) * 1000 * 1000
        prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({'model': key,
                     'accuracy': accuracy_score(y_test, pred),
                     'macro_f1': f1_score(y_test, pred, average='macro'),
                     'precision': precision_score(y_test, pred, zero_division=0),
                     'recall': recall_score(y_test, pred),
                     'fpr': fp / (fp + tn),
                     'roc_auc': roc_auc_score(y_test, prob) if prob is not None else float('nan'),
                     'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
                     'size_mb': f.stat().st_size / 1e6,
                     'ms_per_1k_rows': ms_per_1k})

        fig, ax = plt.subplots(figsize=(4.6, 4))
        sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=['Normal', 'Attack'], yticklabels=['Normal', 'Attack'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(key.replace('_', ' ').title())
        fig.tight_layout()
        fig.savefig(cfg.RESULTS_DIR / f'confusion_matrix_{key}.png', dpi=150)
        plt.close(fig)
        print(f'evaluated {key}')

    results = pd.DataFrame(rows).sort_values('macro_f1', ascending=False).reset_index(drop=True)
    results.to_csv(cfg.RESULTS_DIR / 'model_comparison.csv', index=False)
    show = ['model', 'accuracy', 'macro_f1', 'recall', 'fpr', 'roc_auc', 'size_mb', 'ms_per_1k_rows']
    print('\n=== OFFICIAL TEST SET ===')
    print(results[show].round(4).to_string(index=False))
    print(f'\nsaved: {cfg.RESULTS_DIR / "model_comparison.csv"} and confusion_matrix_*.png')


if __name__ == '__main__':
    main()
