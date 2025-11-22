#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 16:37:48 2025

@author: abhijitmishra
"""

import time
import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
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

raw_df = raw_df.drop_duplicates().reset_index(drop=True)
target_col = 'loan_paid_back'

raw_df['grade'] = raw_df['grade_subgrade'].apply(lambda x: (ord(x[0])-65)*10+int(x[1]))
raw_test_df['grade'] = raw_test_df['grade_subgrade'].apply(lambda x: (ord(x[0])-65)*10+int(x[1]))

cat_cols = raw_df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
if 'grade_subgrade' in cat_cols: cat_cols.remove('grade_subgrade')
num_cols = raw_df.select_dtypes(include=['number']).columns.tolist()
if 'grade' not in num_cols: num_cols.append('grade')
if 'id' in num_cols: num_cols.remove('id')
if target_col in num_cols: num_cols.remove(target_col)

train_cols = num_cols + cat_cols

for col in cat_cols:
    raw_df[col] = raw_df[col].astype('category')
    raw_test_df[col] = raw_test_df[col].astype('category')

df_main = raw_df[train_cols+[target_col]].copy()
test_df_main = raw_test_df[train_cols].copy()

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
    if target_col in num_cols: num_cols.remove(target_col)
    if target_col in cat_cols: cat_cols.remove(target_col)
    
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
    return selected

def create_base_models(num_cols, cat_cols, hyperparams=None):
    if hyperparams is None: hyperparams = {}

    xgb_p = hyperparams.get('xgb', {})
    xgb_final = {
        'objective': 'binary:logistic',
        'enable_categorical': True, 
        'eval_metric': 'auc', 
        'random_state': 42,
        'tree_method': 'hist',
        'early_stopping_rounds': 50,
        **xgb_p 
    }
    pipe_xgc = Pipeline([('model', xgb.XGBClassifier(**xgb_final))])
    
    cbc_p = hyperparams.get('cbc', {})
    cbc_final = {
        'cat_features': cat_cols, 
        'loss_function': 'Logloss', 
        'eval_metric': 'AUC', 
        'random_seed': 42, 
        'verbose': 0,
        'early_stopping_rounds': 50,
        **cbc_p
    }
    pipe_cbc = Pipeline([('model', catboost.CatBoostClassifier(**cbc_final))])
    
    lgbm_p = hyperparams.get('lgbm', {})
    lgbm_final = {
        'objective': 'binary', 
        'metric': 'auc', 
        'random_state': 42, 
        'verbose': -1, 
        'n_jobs': -1,
        'early_stopping_round': 50,
        **lgbm_p
    }
    pipe_lgbm = Pipeline([('model', lgb.LGBMClassifier(**lgbm_final))])
    
    dnn_p = hyperparams.get('dnn', {})
    epochs = dnn_p.pop('epochs', 5) 
    bs = dnn_p.pop('batch_size', 256)
    lr = dnn_p.pop('learning_rate', 0.001)
    
    dnn_model = KerasTabularClassifier(num_cols, cat_cols, epochs=epochs, batch_size=bs, learning_rate=lr, verbose=0)
    pipe_dnn = Pipeline([('model', dnn_model)])
    
    base_models = {
        'xgb': pipe_xgc, 'cbc': pipe_cbc, 'lgbm': pipe_lgbm, 'dnn': pipe_dnn
    }
    return base_models

def run_cv_for_tuning(hyperparams, model_to_tune):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []

    for fold, (train_index, val_index) in enumerate(skf.split(df_main[train_cols], df_main[target_col])):
        train_data = df_main.loc[train_index, train_cols+[target_col]].copy()
        y_train = df_main.loc[train_index, target_col]
        val_data = df_main.loc[val_index, train_cols].copy()
        y_val = df_main.loc[val_index, target_col]
        
        curr_num = train_data.select_dtypes(include=['number']).columns.tolist()
        curr_cat = train_data.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
        if target_col in curr_num: curr_num.remove(target_col)
        if target_col in curr_cat: curr_cat.remove(target_col)

        train_eng, val_eng, _, _, _, _ = feature_engineering(
            train_data, val_data, test_df_main.copy(), curr_num, curr_cat, target_col
        )
        
        sel_feats = feature_selection(train_eng, target_col)
        train_eng.drop(columns=[target_col], inplace=True, errors='ignore') 

        X_train = train_eng[sel_feats]
        X_val = val_eng[sel_feats]
        
        final_num = X_train.select_dtypes(include=['number']).columns.tolist()
        final_cat = X_train.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
        
        models = create_base_models(final_num, final_cat, hyperparams)
        model = models[model_to_tune]
        
        if model_to_tune in ('xgb', 'cbc', 'lgbm', 'dnn'):
            es = (X_val, y_val) if model_to_tune == 'cbc' else [(X_val, y_val)]
            model.fit(X_train, y_train, model__eval_set=es)
        else:
            model.fit(X_train, y=y_train)
            
        y_pred = model.predict_proba(X_val)[:,1]
        scores.append(roc_auc_score(y_val, y_pred))
        
    return np.mean(scores)

def get_objective_func(model_target):
    
    def objective(trial):
        hyperparams = {}

        if model_target == 'xgb':
            hyperparams['xgb'] = {
                'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.03, 0.05, 0.1]),
                'max_depth': trial.suggest_categorical('max_depth', [4, 6, 8, 10]),
                'subsample': trial.suggest_categorical('subsample', [0.6, 0.8, 1.0]),
                'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.6, 0.8, 1.0]),
                'n_estimators': 3000, 
            }
            
        elif model_target == 'cbc':
            hyperparams['cbc'] = {
                'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.03, 0.05, 0.1]),
                'depth': trial.suggest_categorical('depth', [4, 6, 8, 10]),
                'one_hot_max_size': trial.suggest_categorical('one_hot_max_size', [2, 10, 20]), 
                'l2_leaf_reg': trial.suggest_categorical('l2_leaf_reg', [1, 3, 5, 9]),
                'iterations': 3000,
            }

        elif model_target == 'lgbm':
            hyperparams['lgbm'] = {
                'learning_rate': trial.suggest_categorical('learning_rate', [0.01, 0.03, 0.05, 0.1]),
                'num_leaves': trial.suggest_categorical('num_leaves', [31, 63, 127]),
                'max_depth': trial.suggest_categorical('max_depth', [-1, 7, 10]), 
                'subsample': trial.suggest_categorical('subsample', [0.6, 0.8, 1.0]),
                'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.6, 0.8, 1.0]),
                'n_estimators': 3000,
            }
            
        elif model_target == 'dnn':
            hyperparams['dnn'] = {
                'epochs': trial.suggest_categorical('epochs', [5, 10, 20]),
                'batch_size': trial.suggest_categorical('batch_size', [256, 512, 1024]),
                'learning_rate': trial.suggest_categorical('learning_rate', [0.001, 0.0005, 0.0001]),
            }

        try:
            return run_cv_for_tuning(hyperparams, model_target)
        except Exception as e:
            print(f"Trial failed for {model_target} with error: {e}")
            return 0.0
    
    return objective

def run_final_stacking_workflow(best_hyperparams):
    print("\n" + "="*60)
    print("STARTING FINAL STACKING WORKFLOW WITH ALL OPTIMIZED MODELS")
    print("="*60 + "\n")
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    base_model_names = ['xgb', 'cbc', 'lgbm', 'dnn']
    meta_features_train = df_main.copy()
    meta_features_train[base_model_names] = 0.0
    
    model_foldwise_test_pred = {m: np.zeros((len(test_df_main), 5)) for m in base_model_names}
    meta_features_test = test_df_main.copy() 

    for fold, (train_index, val_index) in enumerate(skf.split(df_main[train_cols], df_main[target_col])):
        print(f'Fold {fold+1}/5')
        train_data = df_main.loc[train_index, train_cols+[target_col]].copy()
        y_train_fold = df_main.loc[train_index, target_col]
        val_data = df_main.loc[val_index, train_cols].copy()
        y_val_fold = df_main.loc[val_index, target_col]
        
        start_time = time.time()
        
        curr_num = train_data.select_dtypes(include=['number']).columns.tolist()
        curr_cat = train_data.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
        if target_col in curr_num: curr_num.remove(target_col)
        if target_col in curr_cat: curr_cat.remove(target_col)

        train_eng, val_eng, fold_test_df, _, _, _ = feature_engineering(
            train_data, val_data, test_df_main.copy(), curr_num, curr_cat, target_col
        )
        print(f'Time taken for feature eng. {round(time.time() - start_time)}s')
        
        start_time = time.time()
        sel_feats = feature_selection(train_eng, target_col)
        print(f'Time taken for feature selection. {round(time.time() - start_time)}s')
        
        train_eng.drop(columns=[target_col], inplace=True)

        X_train = train_eng[sel_feats]
        X_val = val_eng[sel_feats]
        X_test_fold = fold_test_df[sel_feats]
        
        final_num = X_train.select_dtypes(include=['number']).columns.tolist()
        final_cat = X_train.select_dtypes(include=['category', 'string', 'object']).columns.tolist()
        
        base_models = create_base_models(final_num, final_cat, best_hyperparams)
        
        for model_name, model_pipe in base_models.items():
            print(f'Model: {model_name}')
            start_time = time.time()
            
            if model_name in ('xgb', 'cbc', 'lgbm', 'dnn'):
                es = (X_val, y_val_fold) if model_name == 'cbc' else [(X_val, y_val_fold)]
                model_pipe.fit(X_train, y_train_fold, model__eval_set=es)
            else:
                model_pipe.fit(X_train, y=y_train_fold)
                
            meta_features_train.loc[val_index, model_name] = model_pipe.predict_proba(X_val)[:,1]
            model_foldwise_test_pred[model_name][:, fold] = model_pipe.predict_proba(X_test_fold)[:,1]
            
            print('\n===============================================================')
            print(f'Training time {model_name}: {round(time.time() - start_time)}s')
            print('===============================================================\n')

    for model_name in base_model_names:
        meta_features_test.loc[:, model_name] = model_foldwise_test_pred[model_name].mean(axis=1)

    print('---Training Meta Model---')
    
    meta_features_train['stacking'] = 0.0
    model_cols = base_model_names 
    meta_lr = LogisticRegression(random_state=42)

    for fold, (train_index, val_index) in enumerate(skf.split(df_main[train_cols], df_main[target_col])):
        train_data_meta = meta_features_train.loc[train_index, model_cols]
        val_data_meta = meta_features_train.loc[val_index, model_cols]
        y_train_meta = meta_features_train.loc[train_index, target_col]
        
        meta_lr.fit(train_data_meta, y_train_meta)
        meta_features_train.loc[val_index, 'stacking'] = meta_lr.predict_proba(val_data_meta)[:, 1]

    print('---Metrics (AUC)---')
    for model_name in list(base_models.keys()) + ['stacking']:
        score = roc_auc_score(meta_features_train[target_col], meta_features_train[model_name])
        print(f'ROC AUC: {model_name} = {score:.5f}')

    print('---Generating Submission---')
    meta_lr.fit(meta_features_train[model_cols], meta_features_train[target_col])
    meta_features_test['stacking'] = meta_lr.predict_proba(meta_features_test[model_cols])[:, 1]
    
    meta_features_test[['id', 'stacking']].rename(columns = {'stacking': target_col}).to_csv('submission.csv', index=False)


models_to_tune = ['xgb', 'cbc', 'lgbm', 'dnn']
final_optimized_params = {}

for model_name in models_to_tune:
    print(f"\n>>> OPTIMIZING: {model_name.upper()} <<<\n")
    
    study = optuna.create_study(direction='maximize')
    
    study.optimize(get_objective_func(model_name), n_trials=15) 
    
    print(f"Best {model_name} Params: {study.best_params}")
    
    final_optimized_params[model_name] = study.best_params

run_final_stacking_workflow(final_optimized_params)



















