# -*- coding: utf-8 -*-
"""
AI Network Intrusion Detection System (UNSW-NB15)
Label encoding vs CRC32 target encoding, feature analysis (Pearson / Spearman /
Mutual Information) and VIF.

Target: label  (0 = normal traffic, 1 = malicious traffic)
 
@author:Ahmed Haitham 
"""

# In[] Libraries
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from category_encoders import TargetEncoder
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from CRCTargetEncoder import CRCTargetEncoder #Custom target encoder

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)

TARGET = 'label'
CAT_COLS = ['proto', 'service', 'state']
DROP_COLS = ['id', 'attack_cat']
SAMPLE_N = 30000  


# In[] Analysis function (the template, adapted for a 0/1 target)
def analyze_feature_relationships_classification(df, target_col, random_state=42):
    """Pearson, Spearman and mutual information between each feature and a 0/1 target.
    Pearson with a binary target is the point-biserial correlation.
    Mutual information uses mutual_info_classif (the classification version)."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    results = []
    for feature in X.columns:
        valid_idx = X[feature].notna() & y.notna()
        x_vals = X.loc[valid_idx, feature]
        y_vals = y[valid_idx]
        pearson, _ = pearsonr(x_vals, y_vals)
        spearman, _ = spearmanr(x_vals, y_vals)
        mi = mutual_info_classif(x_vals.values.reshape(-1, 1),
                                 y_vals,
                                 random_state=random_state)[0]
        results.append({'feature': feature,
                        'pearson_r': pearson,
                        'spearman_rho': spearman,
                        'mutual_info': mi})

    results_df = pd.DataFrame(results).sort_values('mutual_info', ascending=False)
    return results_df.reset_index(drop=True)


# In[] Load and clean
train = pd.read_csv('UNSW_NB15_training-set.csv')
test = pd.read_csv('UNSW_NB15_testing-set.csv')
print('train:', train.shape, ' test:', test.shape)
print('missing values (train):', train.isna().sum().sum())

# attack_cat is the attack TYPE. target leakage. Proof:
print('\nattack_cat vs label:')
print(pd.crosstab(train['attack_cat'], train[TARGET]))

# id is only a row number. Drop both columns.
train = train.drop(columns=DROP_COLS)
test = test.drop(columns=DROP_COLS)

# Remove duplicate rows (many identical network flows)
n_before = len(train)
train = train.drop_duplicates().reset_index(drop=True)
test = test.drop_duplicates().reset_index(drop=True)
print(f'\nDuplicate rows removed from train: {n_before - len(train)} (now {len(train)} rows)')
print('Class balance after cleaning (0 = normal, 1 = attack):')
print(train[TARGET].value_counts())


# In[] Label encoding (fitted on the training set)
label_encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    train[f'{col}_label'] = le.fit_transform(train[col])
    label_encoders[col] = le
    print(f'{col}: {train[col].nunique()} categories')


# In[] CRC32 target encoding (fitted on the training set, one encoder per column)
# For a 0/1 target the category mean = fraction of attacks in that category.
target_encoders = {}
for col in CAT_COLS:
    enc = CRCTargetEncoder(cols=[col], smoothing=1, min_samples_leaf=20, noise_scale=1e-3)
    train[f'{col}_target'] = enc.fit_transform(train[[col]], train[TARGET])[col]
    target_encoders[col] = enc

print('\nOverall attack rate (global mean):', round(train[TARGET].mean(), 4))
for col in ['state', 'service']:
    mapping = (train.groupby(col)
               .agg(rows=(TARGET, 'size'), attack_rate=(TARGET, 'mean'),
                    label_code=(f'{col}_label', 'first'),
                    target_encoded=(f'{col}_target', 'first'))
               .sort_values('rows', ascending=False))
    print(f'\n{col}:\n', mapping.round(4).to_string())

# Why the CRC32 offset matters: proto has many rare categories
counts = train['proto'].value_counts()
rare = counts[counts < 20]
print(f'\nproto: {len(counts)} categories, {len(rare)} of them have fewer than 20 rows '
      f'(together only {rare.sum()} rows)')

plain = TargetEncoder(cols=['proto'], smoothing=1, min_samples_leaf=20)
plain_vals = plain.fit_transform(train[['proto']], train[TARGET])['proto']
print('Distinct proto values with plain target encoding :', plain_vals.round(6).nunique())
print('Distinct proto values with CRC32 target encoding :', train['proto_target'].round(6).nunique())
print('(values that differ by less than 0.000001 are counted as equal; without rounding the CRC32 version has',
      train['proto_target'].nunique(), 'distinct values)')

# Check the encoding can be reversed
back = target_encoders['proto'].inverse_transform(
    train[['proto_target']].rename(columns={'proto_target': 'proto'}))
print('proto decoded correctly:', (back['proto'] == train['proto']).all())


# In[] Feature sets
numeric_cols = [c for c in train.select_dtypes('number').columns
                if not c.endswith('_label') and not c.endswith('_target') and c != TARGET]
print('\nnumeric features:', len(numeric_cols))

df_label = train[numeric_cols + [f'{c}_label' for c in CAT_COLS] + [TARGET]]
df_target = train[numeric_cols + [f'{c}_target' for c in CAT_COLS] + [TARGET]]

# The encoders above learned from ALL training rows. The slower measures (mutual
# information and VIF) are computed on the same random sample of SAMPLE_N rows.
df_label_s = df_label.sample(SAMPLE_N, random_state=42)
df_target_s = df_target.sample(SAMPLE_N, random_state=42)
print(f'analysis sample: {len(df_label_s)} rows')


# In[] Pearson / Spearman / Mutual information
res_label = analyze_feature_relationships_classification(df_label_s, TARGET)
res_target = analyze_feature_relationships_classification(df_target_s, TARGET)

print('\n=== LABEL ENCODING (top 15 by mutual information) ===')
print(res_label.head(15).round(4).to_string())
print('\n=== TARGET (CRC32) ENCODING (top 15 by mutual information) ===')
print(res_target.head(15).round(4).to_string())

cmp_rows = []
for col in CAT_COLS:
    for name in ['label', 'target']:
        res = res_label if name == 'label' else res_target
        r = res[res['feature'] == f'{col}_{name}'].iloc[0]
        cmp_rows.append({'column': col, 'encoding': name, 'pearson_r': r['pearson_r'],
                         'spearman_rho': r['spearman_rho'], 'mutual_info': r['mutual_info']})
print('\n=== CATEGORICAL COLUMNS: LABEL vs TARGET ===')
print(pd.DataFrame(cmp_rows).round(4).to_string(index=False))


# In[] VIF (with constant)
def compute_vif(frame):
    X = sm.add_constant(frame.drop(columns=[TARGET]))
    # Perfectly collinear columns make the regression singular: statsmodels warns and
    # returns an enormous VIF (effectively infinity). We silence the warning on purpose.
    with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
        warnings.simplefilter('ignore')
        vif = pd.DataFrame({'feature': X.columns,
                            'VIF': [variance_inflation_factor(X.values, i)
                                    for i in range(X.shape[1])]})
    vif = vif[vif['feature'] != 'const']
    return vif.sort_values('VIF', ascending=False).reset_index(drop=True)


vif_label = compute_vif(df_label_s)
vif_target = compute_vif(df_target_s)
print('\n=== VIF, label version (top 15) ===')
print(vif_label.head(15).to_string())
print('\n=== VIF, target version (top 15) ===')
print(vif_target.head(15).to_string())

high_label = vif_label.loc[vif_label['VIF'] > 5, 'feature'].tolist()
high_target = vif_target.loc[vif_target['VIF'] > 5, 'feature'].tolist()
print(f'\nFeatures with VIF > 5: label version = {len(high_label)}, target version = {len(high_target)}')
print('Target version:', high_target)
print('Only in the label version :', sorted(set(high_label) - set(high_target)))
print('Only in the target version:', sorted(set(high_target) - set(high_label)))


# In[] Check the cause of multicollinearity
# Two features that are exact copies / sums of others -> infinite VIF
print('\nis_ftp_login equals ct_ftp_cmd in every row:', (train['is_ftp_login'] == train['ct_ftp_cmd']).all())
print('max |tcprtt - (synack + ackdat)|:', (train['tcprtt'] - (train['synack'] + train['ackdat'])).abs().max())


# In[] Heatmap 1: all features
corr = df_target.drop(columns=[TARGET]).corr(method='pearson')
plt.figure(figsize=(16, 13))
sns.heatmap(corr, annot=False, cmap='coolwarm', vmin=-1, vmax=1, center=0)
plt.title('Pearson Correlation Matrix (all features, target-encoded version)')
plt.tight_layout()
plt.show()


# In[] Heatmap 2: the features with the highest VIF, with numbers
top_vif = vif_target['feature'].head(12).tolist()
plt.figure(figsize=(11, 9))
sns.heatmap(df_target[top_vif].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            vmin=-1, vmax=1, center=0, annot_kws={'size': 8})
plt.title('Pearson Correlation: the 12 features with the highest VIF')
plt.tight_layout()
plt.show()


# In[] New data: how each encoding handles categories unseen in training
unseen = {c: sorted(set(test[c]) - set(train[c])) for c in CAT_COLS}
print('\nCategories in the test set that never appear in the training set:', unseen)

try:
    label_encoders['state'].transform(test['state'])
except ValueError as e:
    print('\nLabelEncoder on the test set FAILS:', e)

enc_state_test = target_encoders['state'].transform(test[['state']])['state']
mask = test['state'].isin(unseen['state'])
print('Target encoder on the same rows works:')
print(pd.DataFrame({'state': test.loc[mask, 'state'],
                    'encoded': enc_state_test[mask]}).round(5).to_string())
print('(global mean of the training target =', round(train[TARGET].mean(), 5), ')')


# In[] Optional: performance change?
def label_transform(frame, col):
    """Label-encode a column; unseen categories get -1 (LabelEncoder cannot do this itself)."""
    le = label_encoders[col]
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    return frame[col].map(mapping).fillna(-1)


X_train_label = train[numeric_cols].copy()
X_test_label = test[numeric_cols].copy()
X_train_target = train[numeric_cols].copy()
X_test_target = test[numeric_cols].copy()
for col in CAT_COLS:
    X_train_label[col] = train[f'{col}_label']
    X_test_label[col] = label_transform(test, col)
    X_train_target[col] = train[f'{col}_target']
    X_test_target[col] = target_encoders[col].transform(test[[col]])[col]

scores = []
for name, Xtr, Xte in [('label', X_train_label, X_test_label),
                       ('target (CRC32)', X_train_target, X_test_target)]:
    model = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=42)
    model.fit(Xtr, train[TARGET])
    pred = model.predict(Xte)
    prob = model.predict_proba(Xte)[:, 1]
    scores.append({'encoding': name,
                   'accuracy': accuracy_score(test[TARGET], pred),
                   'f1_attack': f1_score(test[TARGET], pred),
                   'roc_auc': roc_auc_score(test[TARGET], prob)})
print('\n=== Random Forest trained on the training set, evaluated on the test set ===')
print(pd.DataFrame(scores).round(4).to_string(index=False))
