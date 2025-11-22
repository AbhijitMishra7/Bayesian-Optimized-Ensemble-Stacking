#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 18:40:04 2025

@author: abhijitmishra
"""


import os
import zipfile

os.makedirs('data', exist_ok=True)

#!kaggle competitions download -c playground-series-s5e11 -p data

zip_path = "data/playground-series-s5e11.zip"
extract_to = "data"

if os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print("Files extracted successfully!")
else:
    print("Zip file not found:", zip_path)