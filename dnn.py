#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 11:58:27 2025

@author: abhijitmishra
"""


import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

class KerasTabularClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, num_cols, cat_cols, epochs=5, batch_size=256, learning_rate=0.001, verbose=0):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.verbose = verbose
        self.model = None
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.encoders = {col: LabelEncoder() for col in cat_cols}
        
    def build_model(self, X_num_shape, cat_vocab_sizes):
        inputs = []
        embeddings = []
        
        for col, vocab_size in cat_vocab_sizes.items():
            input_cat = layers.Input(shape=(1,), name=f'input_{col}')
            inputs.append(input_cat)
            
            embed_dim = min(50, (vocab_size + 1) // 2)
            
            embed = layers.Embedding(input_dim=vocab_size + 1, output_dim=embed_dim, name=f'embed_{col}')(input_cat)
            embed = layers.Flatten()(embed)
            embeddings.append(embed)
            
        input_num = layers.Input(shape=(X_num_shape,), name='input_num')
        inputs.append(input_num)
        
        if embeddings:
            x = layers.Concatenate()(embeddings + [input_num])
        else:
            x = input_num
            
        x = layers.Dense(256)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('swish')(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(128)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('swish')(x)
        x = layers.Dropout(0.2)(x)
        
        x = layers.Dense(64)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('swish')(x)
        x = layers.Dropout(0.1)(x)
        
        output = layers.Dense(1, activation='sigmoid')(x)
        
        model = keras.Model(inputs=inputs, outputs=output)
        
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=[keras.metrics.AUC(name='auc')])
        return model

    def preprocess_data(self, X, training=True):
        X_num = X[self.num_cols].copy()
        X_cat = X[self.cat_cols].copy()
        
        if training:
            X_num = self.imputer.fit_transform(X_num)
            X_num = self.scaler.fit_transform(X_num)
        else:
            X_num = self.imputer.transform(X_num)
            X_num = self.scaler.transform(X_num)
            
        X_cat_encoded = {}
        for col in self.cat_cols:
            vals = X_cat[col].astype(str).fillna('missing') 
            if training:
                self.encoders[col].fit(vals)
                X_cat_encoded[col] = self.encoders[col].transform(vals)
            else:
                classes = set(self.encoders[col].classes_)
                vals = vals.apply(lambda x: x if x in classes else list(classes)[0])
                X_cat_encoded[col] = self.encoders[col].transform(vals)
                
        return X_num, X_cat_encoded

    def fit(self, X, y, eval_set=None): 
        X_num, X_cat_dict = self.preprocess_data(X, training=True)
        train_inputs = [X_cat_dict[col] for col in self.cat_cols] + [X_num]
        
        vocab_sizes = {col: len(self.encoders[col].classes_) for col in self.cat_cols}
        self.model = self.build_model(X_num.shape[1], vocab_sizes)
        
        validation_data = None
        if eval_set:
            X_val_raw, y_val = eval_set[0]
            X_val_num, X_val_cat_dict = self.preprocess_data(X_val_raw, training=False)
            val_inputs = [X_val_cat_dict[col] for col in self.cat_cols] + [X_val_num]
            validation_data = (val_inputs, y_val)
        
        es = callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=5, restore_best_weights=True)
        lr_reduce = callbacks.ReduceLROnPlateau(monitor='val_auc', mode='max', factor=0.5, patience=2, min_lr=1e-6)
        
        self.model.fit(
            train_inputs, y,
            validation_data=validation_data,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[es, lr_reduce],
            verbose=self.verbose
        )
        return self

    def predict_proba(self, X):
        X_num, X_cat_dict = self.preprocess_data(X, training=False)
        inputs = [X_cat_dict[col] for col in self.cat_cols] + [X_num]
        
        pred = self.model.predict(inputs, batch_size=self.batch_size, verbose=0)
        return np.hstack([1-pred, pred])


