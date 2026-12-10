# -*- coding: utf-8 -*-
"""
train_missing.py  -  train the models that do not exist yet and save each one as a
complete pipeline (encoder + scaler + classifier) in models_saved/<key>.joblib.

Examples
    python train_missing.py                       # train every model that is not saved yet
    python train_missing.py --models xgboost      # only XGBoost
    python train_missing.py --force               # re-train even if a .joblib exists
    python train_missing.py --tune                # hyperparameter search (5-fold CV) first
    python train_missing.py --tune --n-iter 30 --cv 5
    python train_missing.py --sample 20000        # quick smoke test on 20k rows

Training uses the full training set (minus exact duplicates) unless --sample is given.
The official test set is never touched here, evaluate_all.py is the only place that uses it.
"""
import argparse
import json
import time

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import models_config as cfg


def parse_args(keys):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', choices=keys, default=keys,
                   help='which models to train (default: all)')
    p.add_argument('--force', action='store_true', help='re-train models that already exist')
    p.add_argument('--tune', action='store_true',
                   help='RandomizedSearchCV before the final fit (slower, usually better)')
    p.add_argument('--n-iter', type=int, default=20, help='random combinations per model')
    p.add_argument('--cv', type=int, default=5, help='stratified CV folds when tuning')
    p.add_argument('--scoring', default='f1', help="metric optimised when tuning, e.g. 'f1' or 'roc_auc'")
    p.add_argument('--sample', type=int, default=None, help='use only N random training rows (smoke test)')
    p.add_argument('--data-dir', default=str(cfg.DATA_DIR), help='folder with the UNSW_NB15 csv files')
    return p.parse_args()


def main():
    all_keys = list(cfg.get_models([]).keys())
    args = parse_args(all_keys)

    cfg.MODELS_DIR.mkdir(exist_ok=True)
    cfg.RESULTS_DIR.mkdir(exist_ok=True)

    X_train, y_train, _, _ = cfg.load_data(args.data_dir)   # test set intentionally ignored
    if args.sample and args.sample < len(X_train):
        X_train = X_train.sample(args.sample, random_state=cfg.RANDOM_STATE)
        y_train = y_train.loc[X_train.index]
    numeric_cols = [c for c in X_train.columns if c not in cfg.CAT_COLS]
    print(f'training rows: {len(X_train)}   attack rate: {y_train.mean():.3f}')

    final_models = cfg.get_models(numeric_cols, n_jobs=-1)
    # while tuning, the search itself runs in parallel, so each model stays single-threaded
    tune_models = cfg.get_models(numeric_cols, n_jobs=1)
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=cfg.RANDOM_STATE)

    log_path = cfg.RESULTS_DIR / 'training_log.csv'
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    new_rows = []

    for key in args.models:
        path = cfg.MODELS_DIR / f'{key}.joblib'
        name = final_models[key]['name']
        if path.exists() and not args.force:
            print(f'[skip] {name}: {path.name} already exists (use --force to re-train)')
            continue

        pipe = final_models[key]['pipeline']
        cv_score, best = None, {}
        print(f'\n=== {name} ===')

        if args.tune:
            t0 = time.time()
            search = RandomizedSearchCV(tune_models[key]['pipeline'], cfg.PARAM_SPACES[key],
                                        n_iter=args.n_iter, scoring=args.scoring, cv=cv,
                                        n_jobs=-1, refit=False, random_state=cfg.RANDOM_STATE)
            search.fit(X_train, y_train)
            cv_score, best = search.best_score_, search.best_params_
            best = {k: (v.item() if hasattr(v, 'item') else v) for k, v in best.items()}
            pipe.set_params(**best)
            print(f'best params: {best}')
            print(f'CV {args.scoring} = {cv_score:.4f}   (search took {time.time() - t0:.0f}s)')

        t0 = time.time()
        pipe.fit(X_train, y_train)
        train_s = time.time() - t0
        joblib.dump(pipe, path, compress=3)      # compressed: small + quick to load on a laptop
        size_mb = path.stat().st_size / 1e6
        print(f'trained in {train_s:.1f}s -> {path.name} ({size_mb:.1f} MB)')

        new_rows.append({'model': key, 'display_name': name, 'tuned': args.tune,
                         f'cv_{args.scoring}': cv_score, 'train_rows': len(X_train),
                         'train_seconds': round(train_s, 1), 'size_mb': round(size_mb, 2),
                         'best_params': json.dumps(best, default=str)})

    if new_rows:
        log = pd.concat([log[~log['model'].isin([r['model'] for r in new_rows])] if len(log) else log,
                         pd.DataFrame(new_rows)], ignore_index=True)
        log.to_csv(log_path, index=False)
        print(f'\ntraining log updated: {log_path}')
    else:
        print('\nnothing to train.')


if __name__ == '__main__':
    main()
