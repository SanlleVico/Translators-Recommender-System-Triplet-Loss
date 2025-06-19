import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from collections import defaultdict
import random

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

from pytorch_metric_learning import losses, miners, distances, testers
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.samplers import MPerClassSampler

import joblib

from collections import Counter


import os
base_dir = os.path.dirname(__file__)
translator_dataset_initial = pd.read_csv(os.path.join(base_dir, "..", "final_dataset.csv"))

for col in ['source_languages', 'target_languages', 'task_type_counts',
            'industry_sector_counts', 'industry_subsector_counts', 'working_days']:
    translator_dataset_initial[col] = translator_dataset_initial[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

#Function for discretizing source and target language features
def explode_list_column(df, column_name, prefix):
    #df[column_name] = df[column_name].apply(ast.literal_eval)

    unique_values = sorted(set(val for sublist in df[column_name] for val in sublist))

    # Create the new columns as a dictionary of lists
    new_columns = {
        f'{prefix}_{val}': [int(val in lst) for lst in df[column_name]]
        for val in unique_values
    }

    # Create a new DataFrame and concat it
    new_df = pd.DataFrame(new_columns, index=df.index)
    df = pd.concat([df, new_df], axis=1)

    return df

#Function for separating task_type_counts,	industry_sector_counts,	industry_subsector_counts features
def explode_dict_column(df, column_name, prefix):
    #df[column_name] = df[column_name].apply(ast.literal_eval)
    all_keys = sorted(set(k for d in df[column_name] for k in d))

    new_columns = {
        f'{prefix}_{key}': [d.get(key, 0) for d in df[column_name]]
        for key in all_keys
    }

    new_df = pd.DataFrame(new_columns, index=df.index)
    df = pd.concat([df, new_df], axis=1)

    return df

translator_dataset = explode_list_column(translator_dataset_initial, 'source_languages', 'src_lang')
translator_dataset = explode_list_column(translator_dataset, 'target_languages', 'tgt_lang')
translator_dataset = explode_dict_column(translator_dataset, 'task_type_counts', 'task_type')
translator_dataset = explode_dict_column(translator_dataset, 'industry_sector_counts', 'sector')

days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

for i, day in enumerate(days):
    translator_dataset[f'works_{day}'] = translator_dataset['working_days'].apply(lambda x: x[i])

translator_dataset = translator_dataset.drop(columns=['source_languages', 'target_languages', 'task_type_counts', "industry_sector_counts", "industry_subsector_counts", "working_days"])


task_dataset_initial = pd.read_csv(os.path.join(base_dir, "..", "general.csv"), sep=';', encoding="ISO-8859-1")


task_dataset_initial.drop(["PM", "TASK_ID", "COST", "START", "END", "MANUFACTURER", "MANUFACTURER_INDUSTRY_GROUP", "MANUFACTURER_INDUSTRY", "MANUFACTURER_SUBINDUSTRY"], axis=1, inplace=True)

# Define the categorical columns
classfeatures = ["TASK_TYPE", "SOURCE_LANG", "TARGET_LANG",
                 "MANUFACTURER_SECTOR",]

# Initialize OneHotEncoder
encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')

# Fit and transform all categorical columns at once
encoded_array = encoder.fit_transform(task_dataset_initial[classfeatures])

joblib.dump(encoder, os.path.join(base_dir, "encoder.pkl"))

# Create DataFrame with encoded values
encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(classfeatures), index=task_dataset_initial.index)

# Drop original categorical columns and join the encoded ones
task_dataset = task_dataset_initial.drop(columns=classfeatures)
task_dataset = pd.concat([task_dataset, encoded_df], axis=1)

task_dataset.drop(['ASSIGNED', 'READY', 'WORKING', 'DELIVERED', 'RECEIVED', 'CLOSE', "HOURS"], axis=1, inplace=True)

def preprocess_data(tasks_df, translators_df):
    # Extract features (simple placeholder - refine based on your real columns)
    task_features = tasks_df.drop(columns=["TRANSLATOR", "PROJECT_ID", "QUALITY_EVALUATION"], errors="ignore")
    translator_features = translators_df.drop(columns=["Translator"], errors="ignore")

    # Normalize numeric features
    scaler_task = StandardScaler()
    scaler_translator = StandardScaler()

    X_tasks = scaler_task.fit_transform(task_features.fillna(0).astype(np.float32))
    X_translators = scaler_translator.fit_transform(translator_features.fillna(0).astype(np.float32))

    return X_tasks, X_translators, tasks_df, translators_df, scaler_task, scaler_translator

X_tasks, X_translators, tasks_df, translators_df, scaler_task, scaler_translator = preprocess_data(task_dataset, translator_dataset)

joblib.dump(scaler_task, os.path.join(base_dir, "scaler_task.pkl"))





#Takes task features X and translator IDs labels
#Converts data to PyTorch tensors

# Step 1: Original label encoding
task_labels = tasks_df["TRANSLATOR"]#0                  Victor
valid_mask = task_labels.notna()#0  True, rows have non-missing translator values

y_cat = task_labels[valid_mask].astype("category")#0                  Victor
original_X = X_tasks[valid_mask.to_numpy()]
original_y = y_cat

# Limit maximum number of tasks per translator (e.g., 500 before split)
limited_df = pd.DataFrame({
    'translator': y_cat.values,
    'index': np.arange(len(y_cat))
})

limited_sampled_indices = (
    limited_df
    .groupby('translator', group_keys=False)
    .apply(lambda x: x.sample(n=min(len(x), 500), random_state=42))
)['index'].tolist()

X_limited = original_X.copy()
X_limited = original_X[limited_sampled_indices]
y_limited = y_cat.iloc[limited_sampled_indices]

# Step 2: Encode translator labels to integer codes
y_codes = y_limited.cat.codes

# Step 3: Split into frequent and rare translators
translator_counts = y_limited.value_counts()
frequent_ids = translator_counts[translator_counts > 1].index
rare_ids = translator_counts[translator_counts == 1].index

frequent_mask = y_limited.isin(frequent_ids)
rare_mask = y_limited.isin(rare_ids)

X_frequent = X_limited[frequent_mask]
y_frequent = y_codes[frequent_mask]

X_rare = X_limited[rare_mask]
y_rare = y_codes[rare_mask]




print("scrub done")