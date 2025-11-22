#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 16:23:46 2025

@author: abhijitmishra
"""


import os
import time
import zipfile
import shutil
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import catboost
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from itertools import combinations
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression, mutual_info_classif

from dnn import KerasTabularClassifier

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)


raw_df = pd.read_csv('data/train.csv')
raw_test_df = pd.read_csv('data/test.csv')

raw_df.head()
cols = raw_df.columns

raw_df = raw_df.drop_duplicates().reset_index(drop=True)

target_col = 'loan_paid_back'

train_cols = [c for c in cols if c not in ('id', target_col)]

num_cols = raw_df.select_dtypes(include=['number']).columns.tolist()
num_cols = [c for c in num_cols if c in train_cols]

cat_cols = raw_df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()


#EDA
raw_df.describe()
raw_df.info()

for col in cat_cols:
    print(raw_df[col].value_counts())


#Ordinal feature handling
raw_df['grade'] = raw_df['grade_subgrade'].apply(lambda x: (ord(x[0])-65)*10+int(x[1]))
raw_test_df['grade'] = raw_test_df['grade_subgrade'].apply(lambda x: (ord(x[0])-65)*10+int(x[1]))


cat_cols.remove('grade_subgrade')
num_cols.append('grade')

train_cols = num_cols + cat_cols

for col in cat_cols:
    raw_df[col] = raw_df[col].astype('category')
    raw_test_df[col] = raw_test_df[col].astype('category')
    

df = raw_df[train_cols+[target_col]]
test_df = raw_test_df[train_cols]






def feature_engineering(df, val_df, test_df, num_cols, cat_cols, target_col):
    df[num_cols] = df[num_cols].astype('float32')
    val_df[num_cols] = val_df[num_cols].astype('float32')
    test_df[num_cols] = test_df[num_cols].astype('float32')

    tar_enc_cols = []
    new_train_cols = {}
    new_val_cols = {}
    new_test_cols = {}
    
    for col in cat_cols:
        col_mean_map = df.groupby(col, observed=True)[target_col].mean().to_dict()
        col_ct_map = df.groupby(col, observed=True)[target_col].count().to_dict()
        new_train_cols[f'{col}_target_mean'] = df[col].map(col_mean_map).astype('float32')
        new_train_cols[f'{col}_target_ct'] = df[col].map(col_ct_map).astype('float32')
        new_val_cols[f'{col}_target_mean'] = val_df[col].map(col_mean_map).astype('float32')
        new_val_cols[f'{col}_target_ct'] = val_df[col].map(col_ct_map).astype('float32')
        new_test_cols[f'{col}_target_mean'] = test_df[col].map(col_mean_map).astype('float32')
        new_test_cols[f'{col}_target_ct'] = test_df[col].map(col_ct_map).astype('float32')
        tar_enc_cols.append(f'{col}_target_mean')
    
    agg_cols = []
    for col in cat_cols:
        for num in num_cols:
            mean_map = df.groupby(col, observed=True)[num].mean().to_dict()
            col_name = f'avg_{num}_for_this_{col}'
            new_train_cols[col_name] = df[col].map(mean_map).astype('float32')
            new_val_cols[col_name] = val_df[col].map(mean_map).astype('float32')
            new_test_cols[col_name] = test_df[col].map(mean_map).astype('float32')
            agg_cols.append(col_name)
            
    df = pd.concat([df, pd.DataFrame(new_train_cols, index=df.index)], axis=1)
    val_df = pd.concat([val_df, pd.DataFrame(new_val_cols, index=val_df.index)], axis=1)
    test_df = pd.concat([test_df, pd.DataFrame(new_test_cols, index=test_df.index)], axis=1)
    
    def arithmetic_comb(input_df, num_cols):
        combs = combinations(num_cols, r=2)
        new_data = {}
        ari_cols = []
        for c in combs:
            col_add = input_df[c[0]] + input_df[c[1]]
            col_mult = input_df[c[0]] * input_df[c[1]]
            col_div = input_df[c[0]] / (input_df[c[1]] + 1e-5)
            new_data[f'{c[0]}+{c[1]}'] = col_add
            new_data[f'{c[0]}*{c[1]}'] = col_mult
            new_data[f'{c[0]}/{c[1]}'] = col_div
            ari_cols.extend([f'{c[0]}+{c[1]}', f'{c[0]}*{c[1]}', f'{c[0]}/{c[1]}'])
        
        new_df = pd.concat([input_df, pd.DataFrame(new_data, index=input_df.index)], axis=1)
        return new_df, ari_cols

    df, ari_cols = arithmetic_comb(df, num_cols)
    val_df, _ = arithmetic_comb(val_df, num_cols)
    test_df, _ = arithmetic_comb(test_df, num_cols)
        
    return df, val_df, test_df, ari_cols, tar_enc_cols, agg_cols


def feature_selection(df, target_col):
    num_cols = df.select_dtypes(include=['number']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    
    y = df[target_col]
    X = df[num_cols + cat_cols].copy()

    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c].astype(str))

    selector = VarianceThreshold(threshold=1e-5)
    X_nzv = selector.fit_transform(X)
    kept_cols = X.columns[selector.get_support()]
    
    X = X[kept_cols]
    
    numeric_cols_kept = X.select_dtypes(include=['number']).columns
    X[numeric_cols_kept] = X[numeric_cols_kept].astype('float32')

    numeric_X = X.select_dtypes(include=['number'])
    corr = numeric_X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    
    if y.dtype.kind in "fc":
        mi_all = mutual_info_regression(numeric_X, y)
    else:
        mi_all = mutual_info_classif(numeric_X, y)
    
    mi_map = dict(zip(numeric_X.columns, mi_all))

    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > 0.95].tolist()
        for hc in high_corr:
            mi_col = mi_map.get(col, 0)
            mi_hc = mi_map.get(hc, 0)
            drop = hc if mi_col >= mi_hc else col
            to_drop.add(drop)

    X = X.drop(columns=list(to_drop))
    
    final_num = X.select_dtypes(include=['number']).columns.tolist()
    final_cat = X.select_dtypes(include=['object', 'string', 'category']).columns.tolist()

    enc_X = X.copy()
    for c in final_cat:
        enc_X[c] = enc_X[c].astype('category').cat.codes

    if y.dtype.kind in "fc":
        mi = mutual_info_regression(enc_X, y)
    else:
        mi = mutual_info_classif(enc_X, y)

    mi_scores = dict(zip(enc_X.columns, mi))
    top_k = 50
    
    selected = sorted(mi_scores, key=mi_scores.get, reverse=True)[:top_k]
    
    #For even more filtering we can use Permutation feature combination
    
    return selected
    
    


base_model_names = ['xgb', 'cbc', 'lgbm', 'dnn']


def create_base_models(num_cols, cat_cols):
    xgc = xgb.XGBClassifier(n_estimators = 1000, objective='binary:logistic',
                            enable_categorical=True, tree_method='hist',verbosity=0,
                            eval_metric = 'auc', early_stopping_rounds=50, random_state=42)
    
    pipe_xgc = Pipeline([('model', xgc)])
    
    cbc = catboost.CatBoostClassifier(
        iterations=1000,
        cat_features=cat_cols, 
        loss_function='Logloss',
        eval_metric='AUC',
        early_stopping_rounds=50,
        random_seed=42,
        verbose=10
    )
    
    pipe_cbc = Pipeline([('model', cbc)])
    
    lgbc = lgb.LGBMClassifier(
        n_estimators=1000,
        objective='binary',
        metric='auc',
        early_stopping_round=50,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    
    pipe_lgbm = Pipeline([('model', lgbc)])
    
    dnn = KerasTabularClassifier(num_cols, cat_cols, epochs = 3, batch_size=512)
    
    pipe_dnn = Pipeline([('model', dnn)])
    
    
    base_models = {
        'xgb': pipe_xgc,
        'cbc': pipe_cbc,
        'lgbm': pipe_lgbm,
        'dnn': pipe_dnn
    }
    
    return base_models



n_models = len(base_model_names)

n_folds = 5

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

meta_features_train = df

meta_features_test = test_df


model_foldwise_test_pred = {}

for model_name in base_model_names:
    model_foldwise_test_pred[model_name] = np.zeros((len(test_df), n_folds))


for fold, (train_index, val_index) in enumerate(skf.split(df[train_cols], df[target_col])):
    print(f'Fold no. {fold+1}')
    train_data = df.loc[train_index, train_cols+[target_col]]
    y_train_fold = df.loc[train_index, target_col]
    val_data = df.loc[val_index, train_cols]
    y_val_fold = df.loc[val_index, target_col]
    start_time = time.time()
    num_cols = train_data.select_dtypes(include=['number']).columns.tolist()
    cat_cols = train_data.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    train_data, val_data, fold_test_df, ari_cols, tar_enc_cols, agg_cols = feature_engineering(train_data, val_data, test_df, num_cols, cat_cols, target_col)
    print(f'Time taken for feature eng. {round(time.time() - start_time)}s')
    start_time = time.time()
    selected_features = feature_selection(train_data, target_col)
    print(f'Time taken for feature selection. {round(time.time() - start_time)}s')
    train_data.drop(columns=[target_col], inplace=True)
    
    train_data = train_data[selected_features]
    
    val_data = val_data[selected_features]
    
    fold_test_df = fold_test_df[selected_features]
    
    num_cols = train_data.select_dtypes(include=['number']).columns.tolist()
    cat_cols = train_data.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
    
    base_models = create_base_models(num_cols, cat_cols)
    
    for i, (model_name, model_pipe) in enumerate(base_models.items()):
        print(f'Model: {model_name}')
        start_time = time.time()
        if model_name in ('xgb', 'cbc', 'lgbm', 'dnn'):
            if model_name == 'cbc':
                fit_eval_set = (val_data, y_val_fold)  #catboost uses a tuple
            else:
                fit_eval_set = [(val_data, y_val_fold)]   #others use a list
            model_pipe.fit(train_data, y_train_fold, model__eval_set = fit_eval_set)
        else:
            model_pipe.fit(train_data, y = y_train_fold)
        meta_features_train.loc[val_index, model_name] = model_pipe.predict_proba(val_data)[:,1]
        model_foldwise_test_pred[model_name][:, fold] = model_pipe.predict_proba(fold_test_df) [:,1]
        print('\n===============================================================\n\n')
        print(f'Training time {model_name}: {round(time.time() - start_time)}s\n\n')
        print('===============================================================\n\n')
        

for model_name in base_model_names:
    meta_features_test.loc[:, model_name] = model_foldwise_test_pred[model_name].mean(axis = 1)
  


meta_features_train.head()
meta_features_train.info()


cat_cols = meta_features_train.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
num_cols = meta_features_train.select_dtypes(include=['number']).columns.tolist()
if target_col in cat_cols:
    cat_cols.remove(target_col)
if target_col in num_cols:
    num_cols.remove(target_col)

ct_meta = ColumnTransformer(transformers=[
    ('ohe', OneHotEncoder(), cat_cols),
    ('standard_scaler', StandardScaler(), num_cols)
    ], remainder='passthrough')
meta_lr = LogisticRegression(random_state = 42)
#meta_lgbm = lgb.LGBMClassifier(random_state=42)

meta_pipe = Pipeline([
    ('preprocessing', ct_meta),
    ('model', meta_lr)])

meta_train_cols = list(meta_features_train.columns)
meta_train_cols.remove(target_col)

meta_features_train['stacking'] = 0.0


for fold, (train_index, val_index) in enumerate(skf.split(df[train_cols], df[target_col])):
    train_data = meta_features_train.loc[train_index, meta_train_cols]
    val_data = meta_features_train.loc[val_index, meta_train_cols]
    meta_pipe.fit(train_data, y = meta_features_train.loc[train_index, target_col])
    meta_features_train.loc[val_index, 'stacking'] = meta_pipe.predict_proba(val_data)[:, 1]
    


print('---Metrics---')
for model_name in list(base_models.keys())+['stacking']:
    score = roc_auc_score(meta_features_train[target_col], meta_features_train[model_name])
    print(f'ROC AUC: {model_name} = {score}')



model_cols = base_model_names  # ['xgb', 'cbc', 'lgbm', 'dnn']

print('---Training Meta Model---')

meta_features_train['stacking'] = 0.0

meta_lr = LogisticRegression(random_state=42)

for fold, (train_index, val_index) in enumerate(skf.split(df[train_cols], df[target_col])):
    train_data = meta_features_train.loc[train_index, model_cols] 
    val_data = meta_features_train.loc[val_index, model_cols]
    y_train = meta_features_train.loc[train_index, target_col]    
    meta_lr.fit(train_data, y_train)
    meta_features_train.loc[val_index, 'stacking'] = meta_lr.predict_proba(val_data)[:, 1]


print('---Metrics---')
for model_name in list(base_models.keys())+['stacking']:
    score = roc_auc_score(meta_features_train[target_col], meta_features_train[model_name])
    print(f'ROC AUC: {model_name} = {score}')



