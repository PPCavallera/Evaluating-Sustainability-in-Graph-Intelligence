import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json


def create_adjacency_matrix(li, max):
    A = [[0 for _ in range(max + 1)] for _ in range(max + 1)]
    for l in li:
        A[l[0]][l[1]] = 1
        A[l[1]][l[0]] = 1
    return A


def get_raw_data():
    with open("./data/chickenpox.json") as f:
        data = json.load(f)
    di = {}
    for i in range(len(data['FX'])):
        di[str(i)] = data["FX"][i]

    df = pd.DataFrame(di)

    max = 0
    for l in data["edges"]:
        if l[0] > max:
            max = l[0]
        if l[1] > max:
            max = l[1]
    A = create_adjacency_matrix(data["edges"], max)
    A = np.array(A)
    return df, A


def get_processed_data(nb_past):
    with open("./data/chickenpox.json") as f:
        data = json.load(f)
    stacked_target = np.array(data["FX"])
    X = np.array([
        stacked_target[i: i + nb_past, :].T
        for i in range(stacked_target.shape[0] - nb_past)
    ])
    Y = np.array([
        stacked_target[i + nb_past, :].T
        for i in range(stacked_target.shape[0] - nb_past)
    ])
    threshold = round(len(X) * 0.8)
    X_train, X_test = X[:threshold], X[threshold:]
    y_train, y_test = Y[:threshold], Y[threshold:]

    edges = (np.asarray(data["edges"])).reshape((2, 102))

    edges_index = torch.from_numpy(edges)
    edges_attr = torch.from_numpy(np.asarray(
        [1 for _ in range(edges_index.shape[1])]))
    X_train_tensor = torch.from_numpy(X_train)
    y_train_tensor = torch.from_numpy(y_train)

    X_test_tensor = torch.from_numpy(X_test)
    y_test_tensor = torch.from_numpy(y_test)
    return X_train_tensor, y_train_tensor, X_test_tensor, y_test_tensor, edges_index, edges_attr


class CustomDataset(Dataset):
    """
    A custom PyTorch Dataset class.
    """

    def __init__(self, x, edges_index, edges_attr, y):
        # 1. Initialization
        # Load your data here (e.g., file paths, database connection, pandas DataFrame)
        # and store any necessary attributes like transforms.
        self.x = x
        self.edges_index = edges_index
        self.edges_attr = edges_attr
        self.y = y

    def __len__(self):
        # 2. Return the total number of samples in the dataset.
        return len(self.x)

    def __getitem__(self, idx):
        # 3. Retrieve one sample (data and label) at the given index.
        # This is called by the DataLoader.

        # Load sample from storage

        # Apply transforms if provided

        # Return the sample as a tuple of tensors
        return self.x[idx], self.edges_index, self.edges_attr, self.y[idx]


def get_prepared_dataloader(
        X_train_tensor,
        y_train_tensor,
        X_test_tensor,
        y_test_tensor,
        edges_index,
        edges_attr):
    train_dataset = CustomDataset(
        X_train_tensor,
        edges_index,
        edges_attr,
        y_train_tensor)
    test_dataset = CustomDataset(
        X_test_tensor,
        edges_index,
        edges_attr,
        y_test_tensor)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=None,
        shuffle=False,
        drop_last=False)

    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=None,
        shuffle=False,
        drop_last=False)
    return train_dataloader, test_dataloader
