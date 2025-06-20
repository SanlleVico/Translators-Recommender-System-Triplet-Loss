import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from pytorch_metric_learning import losses, miners, distances, testers
from pytorch_metric_learning.utils.accuracy_calculator import AccuracyCalculator
from pytorch_metric_learning.samplers import MPerClassSampler

from sklearn.model_selection import train_test_split

from scrub import X_frequent, X_rare, y_frequent


#------------------------------------------------------------------------------------------------------------------------
#
#          Welcome to our training file. For a further understanding of every part of the code, please we recommend you
#          to have a look at the jupyther notebook, where you will find much more explanations in markdowns.
#
#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#           Define some metrics, and evaluation parameters for our model
#
#------------------------------------------------------------------------------------------------------------------------

distance = distances.CosineSimilarity()#Cosine similarity is used to compare embeddings.

mining_func = miners.TripletMarginMiner(margin = 1, distance=distance, type_of_triplets="semihard")

accuracy_calculator = AccuracyCalculator(
    include=[
        "precision_at_1",
        "mean_average_precision",
        "mean_reciprocal_rank",
        "r_precision",
    ],
    k = 10
)

loss_func = losses.TripletMarginLoss(margin=1, distance=distance)

#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Neural Network definition, and class definition
#
#------------------------------------------------------------------------------------------------------------------------

#2 layers: 169 -> 256 → 128 → output_dim
#The output is L2-normalized, which is important for cosine similarity.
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


#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Map the translators that have made only one task to its nearest neighbour, and prepare the substets
#
#------------------------------------------------------------------------------------------------------------------------


# Step 4: Use KNN to map rare translator samples to frequent ones
knn = NearestNeighbors(n_neighbors=1, metric="cosine")
knn.fit(X_frequent)
distances, indices = knn.kneighbors(X_rare)
y_rare_mapped = y_frequent.iloc[indices.flatten()].to_numpy()

# Step 5: Combine all tasks (with rare translator tasks relabeled)
X_combined = np.vstack([X_frequent, X_rare])
y_combined = np.hstack([y_frequent.to_numpy(), y_rare_mapped])

# Step 7: Limit number of tasks per translator in each split
def limit_per_translator(X, y, max_tasks):
    df = pd.DataFrame({
        'translator': y,
        'index': np.arange(len(y))
    })
    sampled_indices = (
        df
        .groupby("translator", group_keys=False)
        .apply(lambda x: x.sample(n=min(len(x), max_tasks), random_state=42))
    )["index"].tolist()
    return X[sampled_indices], y[sampled_indices]

# Step 6: Train/test split (stratified by updated label)
X_train, X_test, y_train, y_test = train_test_split(
    X_combined, y_combined, test_size=0.2, stratify=y_combined, random_state=42
)

X_train, y_train = limit_per_translator(X_train, y_train, max_tasks=500)
X_test, y_test = limit_per_translator(X_test, y_test, max_tasks=600)

train_dataset = TranslatorTaskDataset(X_train, y_train)
test_dataset = TranslatorTaskDataset(X_test, y_test)

# Each batch will try to contain 4 examples per class
sampler = MPerClassSampler(labels=y_train, m=2, length_before_new_iter=len(y_train))

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=256, sampler=sampler, num_workers=0)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=256, shuffle=False,num_workers=0)

#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Training and test functions
#
#------------------------------------------------------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train(model, loss_func, mining_func, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    loss_values = []

    for batch_idx, (data, labels) in enumerate(train_loader):
        data = data.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        embeddings = model(data)

        indices_tuple = mining_func(embeddings, labels)
        loss = loss_func(embeddings, labels, indices_tuple)

        total_loss += loss.item()
        loss_values.append(loss.item())

        loss.backward()
        optimizer.step()

        if batch_idx % 300 == 0:
            print("Epoch {} Iteration {}: Loss = {}, Number of mined triplets = {}".format(epoch, batch_idx, loss, mining_func.num_triplets))

    average_loss = total_loss / (batch_idx + 1)
    return average_loss, loss_values


def get_all_embeddings(dataset, model):
    tester = testers.BaseTester(dataloader_num_workers=0)
    return tester.get_all_embeddings(dataset, model.to(device))  # <-- Make sure model is on correct device


def compute_precision_at_k(query_embeddings, query_labels, ref_embeddings, ref_labels, ks=[1, 5, 10]):
    # Normalize embeddings for cosine similarity
    query_embeddings = F.normalize(query_embeddings, dim=1)
    ref_embeddings = F.normalize(ref_embeddings, dim=1)

    # Compute cosine similarity matrix: [num_queries, num_refs]
    similarity = torch.matmul(query_embeddings, ref_embeddings.T)

    # Get top max_k indices
    max_k = max(ks)
    topk_similarities, topk_indices = torch.topk(similarity, k=max_k, dim=1)

    # Gather top-k labels
    topk_labels = ref_labels[topk_indices]  # [num_queries, max_k]

    # Match top-k predictions with actual labels
    correct = (topk_labels == query_labels.unsqueeze(1))  # [num_queries, max_k]

    # Calculate precision@k
    precision_scores = {}
    for k in ks:
        precision_at_k = correct[:, :k].any(dim=1).float().mean().item()
        precision_scores[f'precision@{k}'] = precision_at_k

    return precision_scores

def test(train_embeddings, train_labels, test_embeddings, test_labels, model, accuracy_calculator):
    model.eval()

    # Fix shape
    train_labels = train_labels.squeeze()
    test_labels = test_labels.squeeze()

    print("Computing metrics...")
    accuracies = accuracy_calculator.get_accuracy(query=test_embeddings, reference=train_embeddings, query_labels=test_labels, reference_labels=train_labels)
    reverse_accuracies = accuracy_calculator.get_accuracy(query = train_embeddings, reference = test_embeddings, query_labels = train_labels, reference_labels = test_labels)

    # Print all computed metrics
    print("METRICS:\n")
    for metric, value in accuracies.items():
        print(f"{metric}: {value:.4f}")
    
    print("REVERSE METRICS:\n")
    for metric, value in reverse_accuracies.items():
        print(f"{metric}: {value:.4f}")

    print("\n")
    
    # Compute precision at k
    precision_scores = compute_precision_at_k(
        query_embeddings=test_embeddings,
        query_labels=test_labels,
        ref_embeddings=train_embeddings,
        ref_labels=train_labels,
        ks=[1, 5, 10]
    )

    print(f"Top-1 Accuracy (correct is 1st): {precision_scores['precision@1']:.4f}")
    print(f"Top-5 Accuracy (correct in top 5): {precision_scores['precision@5']:.4f}")
    print(f"Top-10 Accuracy (correct in top 10): {precision_scores['precision@10']:.4f}")
    
    return accuracies, precision_scores['precision@1'], precision_scores['precision@5'], precision_scores['precision@10']


#------------------------------------------------------------------------------------------------------------------------

#------------------------------------------------------------------------------------------------------------------------
#
#          Training loop
#
#------------------------------------------------------------------------------------------------------------------------


margin = 1 # consistent margin for both miner and loss

input_dim = X_train.shape[1]
model = EmbeddingNet(input_dim=input_dim).to(device)

# Optimizer and LR scheduler
optimizer = optim.Adam(model.parameters(), lr=0.005)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

num_epochs = 20

epoch_losses = []
precision_at1_list = []  # to store precision@1 (k=1)
precision_at5_list = []  # to store precision@5 (k=5)
precision_at10_list = [] # to store precision@10 (k=10)

best_model_state = None
best_precision_at1 = -1

for epoch in range(1, num_epochs + 1):
    loss, loss_list = train(model, loss_func, mining_func, train_loader, optimizer, epoch)
    scheduler.step()  # Step the scheduler at the end of each epoch

    train_embeddings, train_labels = get_all_embeddings(train_dataset, model)
    test_embeddings, test_labels = get_all_embeddings(test_dataset, model)

    #Evaluate after each epoch
    acc, p1, p5, p10 = test(train_embeddings, train_labels, test_embeddings, test_labels, model, accuracy_calculator)
    
    epoch_losses.append(loss)
    precision_at1_list.append(p1)
    precision_at5_list.append(p5)
    precision_at10_list.append(p10)

    if precision_at1_list[-1] > best_precision_at1:
        best_precision_at1 = precision_at1_list[-1] 
        best_model_state = model.state_dict()
        print(f"New best model saved at epoch {epoch} with precision@1 = {best_precision_at1:.4f}")

# Save the best model to file
torch.save(best_model_state, "best_triplet_model.pt")
print("Best model saved as 'best_triplet_model.pt'")

