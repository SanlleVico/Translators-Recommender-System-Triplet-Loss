import pandas as pd
import numpy as np
import ast

from sklearn.neighbors import NearestNeighbors
import os


import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_metric_learning import testers
import joblib

import torch

from scrub import original_X , original_y

import csv
import subprocess

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "best_triplet_model.pt")
ENCODER_PATH = os.path.join(BASE_DIR, "encoder.pkl")
SCALER_TASK_PATH = os.path.join(BASE_DIR, "scaler_task.pkl")
GENERAL_CSV_PATH = os.path.join(BASE_DIR, "..", "general.csv")
#------------------------------------------------------------------------------------------------------------------------
#
#          Welcome to our inference file. For a further understanding of every part of the code, please we recommend you
#          to have a look at the jupyther notebook, where you will find much more explanations in markdowns.
#
#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Load the dataset of translator
#
#------------------------------------------------------------------------------------------------------------------------

translator_dataset_initial = pd.read_csv("final_dataset.csv")

for col in ['source_languages', 'target_languages', 'task_type_counts',
            'industry_sector_counts', 'industry_subsector_counts', 'working_days']:
    translator_dataset_initial[col] = translator_dataset_initial[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)


#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Re-use some things from the training because we don't want to train the model at each query
#
#------------------------------------------------------------------------------------------------------------------------


class EmbeddingNet(nn.Module):
    def __init__(self, input_dim, output_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0),

            nn.Linear(128, output_dim)
)

    def forward(self, x):
        return F.normalize(self.encoder(x), p=2, dim=1)

    def get_embedding(self, x):
        return self.forward(x)


class TranslatorTaskDataset(torch.utils.data.Dataset):
    def __init__(self, X, labels):
        self.X = torch.tensor(X, dtype=torch.float32)
        if isinstance(labels, pd.Series):
            labels = labels.to_numpy()
        self.labels = torch.tensor(labels, dtype=torch.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.labels[idx]

    def get_labels(self):
        return self.labels


def get_all_embeddings(dataset, model):
    tester = testers.BaseTester(dataloader_num_workers=0)
    return tester.get_all_embeddings(dataset, model.to(device))

#------------------------------------------------------------------------------------------------------------------------
#
#          Reload the saved model after training
#
#------------------------------------------------------------------------------------------------------------------------


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = EmbeddingNet(150)

model.load_state_dict(torch.load(MODEL_PATH))

model.eval()



#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          For training we didn't use all tasks neither all translators. Use them all for inference
#
#------------------------------------------------------------------------------------------------------------------------

original_labels = original_y.cat.codes.to_numpy()

original_dataset = TranslatorTaskDataset(original_X, original_labels)
original_loader = torch.utils.data.DataLoader(original_dataset, batch_size=256, shuffle=False, num_workers=0)

original_embeddings, original_labels = get_all_embeddings(original_dataset, model)
#NEW. Cojo solo 3000 paraprobar
original_embeddings = original_embeddings[:3000]
original_labels = original_labels[:3000]

#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Inference functions
#
#------------------------------------------------------------------------------------------------------------------------


# Apply same preprocessing as during training
def preprocess_query_task(query_task, encoder):
    # Define the categorical columns
    classfeatures = ["TASK_TYPE", "SOURCE_LANG", "TARGET_LANG", "MANUFACTURER_SECTOR"]

    #transform all categorical columns at once with the pre-trained encoder
    encoded_array = encoder.transform(query_task[classfeatures])

    # Create DataFrame with encoded values
    encoded_df = pd.DataFrame(encoded_array, columns=encoder.get_feature_names_out(classfeatures), index=query_task.index)

    # Drop original categorical columns and join the encoded ones
    query_task = query_task.drop(columns=classfeatures)
    query_task = pd.concat([query_task, encoded_df], axis=1)
    return query_task

# Normalize using the same scaler
def normalize_query_task(query_task):
    scaler_task = joblib.load(SCALER_TASK_PATH)
    
    query_task_scaled = scaler_task.transform(query_task.fillna(0).astype(np.float32))
    return query_task_scaled

# Embed the query task
def embed_query_task(query_tensor, model):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        query_tensor = torch.tensor(query_tensor, dtype=torch.float32).to(device)
        embedding = model(query_tensor).cpu().numpy()
    return embedding

def retrieve_top_k(query_embedding, task_embeddings, original_labels, original_y, k=5, max_search_limit=1000):
    if hasattr(query_embedding, "detach"):
        query_embedding = query_embedding.detach().cpu().numpy()

    current_k = min(k, max_search_limit)  # Start with a reasonable multiplier
    unique_translators = {}
    
    while len(unique_translators) < k and current_k <= max_search_limit:
        nn = NearestNeighbors(n_neighbors=current_k, metric="cosine")
        nn.fit(task_embeddings)
        distances, indices = nn.kneighbors(query_embedding)

        similarities = 1 - distances[0]
        label_indices = [int(original_labels[i]) for i in indices[0]]
        top_translator_names = [original_y[i] for i in label_indices]

        candidate_matches = zip(top_translator_names, similarities)

        # Keep only the highest score per unique translator
        for name, score in candidate_matches:
            if name not in unique_translators or score > unique_translators[name]:
                unique_translators[name] = score

        if len(unique_translators) < k:
            current_k = min(current_k + 5, max_search_limit)  # Increase window to look further

    # Sort by similarity and take top k
    sorted_translators = sorted(unique_translators.items(), key=lambda x: x[1], reverse=True)[:k]
    return sorted_translators


def display_translator(top_20):
    statistics = {}
    for tr, score in top_20:
        tr_row = translator_dataset_initial[translator_dataset_initial["Translator"].str.lower() == tr.lower()]
        tr_row = tr_row.iloc[0]
        
        statistics[tr] = {
            "Average quality": tr_row["average_quality_evaluation"],
            "Average cost per hour": tr_row["average_cost_per_hour"],
            "Performance rendiment": tr_row["rendiment_scaled"],
            "Source languages": tr_row["source_languages"],
            "Target languages": tr_row["target_languages"],
            "Experience": tr_row["experience"],
            "Task Type": tr_row["task_type_counts"],
            "Sectors": tr_row["industry_sector_counts"],
            "Start working": tr_row["start_working"],
            "End working": tr_row["end_working"],
            "Working days": tr_row["working_days"]
        }

    for name, score in top_20:
        print(f"{name}: {score:.4f}")

        for k, v in statistics[name].items():
            print(f"{k}: {v}")
            
        print("\n")


#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          When the query arrives, retrieve the best translators
#
#------------------------------------------------------------------------------------------------------------------------
# === 1. LLEGIR L'ÚLTIMA FILA DEL CSV (última tasca enviada des d'index.html) ===
query_raw = pd.read_csv("last_query.csv")
query = query_raw.iloc[-1]  # <-- agafa l'última fila
# === NEW. Abre el dataset original y busca el nombre del traductor (ground truth)
# Encontramos la fila que coincide con la query (por ejemplo, por task_id o combinación de campos)
# Si hay un ID único para la tarea, mejor. Si no, buscamos por los campos que definen la tarea.
final_dataset = pd.read_csv("final_dataset.csv")

source_language = query.get("source_language")
target_language = query.get("target_language")
task_type = query.get("task_type")
sector = query.get("sector")

# Función para verificar si un elemento está en una lista/diccionario codificado como string
def match_row(row):
    try:
        source_list = ast.literal_eval(row['source_languages'])
        target_list = ast.literal_eval(row['target_languages'])
        task_dict = ast.literal_eval(row['task_type_counts'])
        sector_dict = ast.literal_eval(row['industry_sector_counts'])
    except (ValueError, SyntaxError):
        return False  # Salta si el formato es incorrecto

    match = (
        (source_language in source_list) and
        (target_language in target_list) and
        (task_type in task_dict) and
        (sector in sector_dict)
    )
    
    return match

# Filtrar las filas que coincidan con los valores de la query
matches = final_dataset[final_dataset.apply(match_row, axis=1)]

# Obtener el traductor original si hay coincidencias
if len(matches) > 0:
    original_translator = matches.iloc[0]['Translator']
else:
    original_translator = None

# === 2. ASSIGNAR A VARIABLES ELS CAMPS NECESSARIS (amb tipus correctes) ===
source_language = query.get("source_language", "")
target_language = query.get("target_language", "")
task_type = query.get("task_type", "")
sector = query.get("sector", "unknown")

# Cast a float amb control d'errors
try:
    average_cost_per_hour = float(query.get("average_cost_per_hour", 0))
except (ValueError, TypeError):
    average_cost_per_hour = 0.0

# === 3. MOSTRAR LA QUERY REBUDA ===
print("QUERY -> inference.py:")
print(f"  Source: {source_language}")
print(f"  Target: {target_language}")
print(f"  Task Type: {task_type}")
print(f"  Sector: {sector}")
print(f"  Cost per hour: {average_cost_per_hour}")

# === 4. CREAR EL DATAFRAME FINAL (el que utilitzarà el model) ===
query_raw_triplet = pd.DataFrame([{
    'HOURLY_RATE': average_cost_per_hour,
    'TASK_TYPE': task_type,
    'SOURCE_LANG': source_language,
    'TARGET_LANG': target_language,
    'MANUFACTURER_SECTOR': sector
}])

print("\n DataFrame Final per al model:")
print(query_raw.to_string(index=False))
print("Columnes:", list(query_raw.columns))
 # --------------------------------------------------------- ALEX
# 2. Preprocess
encoder = joblib.load(ENCODER_PATH)
# encoder.handle_unknown = 'ignore'  # Ensure it ignores unknown categories ***************************************** ALEX
query_preprocessed = preprocess_query_task(query_raw_triplet, encoder)
# 3. Normalize
query_normalized = normalize_query_task(query_preprocessed)
# 4. Embed
query_embedding = embed_query_task(query_normalized, model)
# 5. Retrieve
top_20 = retrieve_top_k(query_embedding, original_embeddings, original_labels, original_y.cat.categories, k=20)

display_translator(top_20)

# ==== SAVE QUERY + TOP 20 TO CSV ====

# Guardo la query por separado (para control)
#NEW. Guardo el nombre del traductor original (ground truth) con la query.
query_raw = query_raw.copy()
query_raw['Original_Translator'] = original_translator
query_raw.to_csv("last_query_SAT.csv", index=False)



# Preparo las filas con los traductores top-20
top_translators_data = []

for name, score in top_20:
    row = translator_dataset_initial[translator_dataset_initial["Translator"].str.lower() == name.lower()].iloc[0]

    top_translators_data.append({
        "Translator": name,
        "average_quality_evaluation": row["average_quality_evaluation"],
        "average_cost_per_hour": row["average_cost_per_hour"],
        "source_languages": row["source_languages"],
        "target_languages": row["target_languages"],
        "experience": row["experience"],
        "task_type_counts": row["task_type_counts"],
        "industry_sector_counts": row["industry_sector_counts"],
        "industry_subsector_counts": row["industry_subsector_counts"],
        "start_working": row["start_working"],
        "end_working": row["end_working"],
        "working_days": row["working_days"],
        "rendiment_scale": row["rendiment_scaled"]
    })

# Guardamos a un CSV
output_file = "top_20_translators.csv"
with open(output_file, mode="w", newline='', encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=top_translators_data[0].keys())
    writer.writeheader()
    writer.writerows(top_translators_data)

print(f"\nSaved top 20 translators to {output_file}")

print("inference done")
print("Running Sat Solver...")
subprocess.run(["python", "models/sat5.py"])
print("SAT Solver completed successfully.")