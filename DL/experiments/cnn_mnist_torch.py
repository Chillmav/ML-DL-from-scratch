import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# -----------------------------
# 1. Load data
# -----------------------------

df_train = pd.read_csv(
    "/mnt/data/pochodnia/ML-DL-from-scratch/DL/data/fashion-mnist_train.csv"
).to_numpy()

df_test = pd.read_csv(
    "/mnt/data/pochodnia/ML-DL-from-scratch/DL/data/fashion-mnist_test.csv"
).to_numpy()

y_train = df_train[:, 0]
X_train = df_train[:, 1:].reshape(60_000, 1, 28, 28)

y_test = df_test[:, 0]
X_test = df_test[:, 1:].reshape(10_000, 1, 28, 28)

# -----------------------------
# 2. Preprocessing
# -----------------------------

X_train = torch.tensor(X_train / 255.0, dtype=torch.float32)
X_test = torch.tensor(X_test / 255.0, dtype=torch.float32)

# CrossEntropyLoss expects class indices, not one-hot labels
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=64,
    shuffle=False
)

# -----------------------------
# 3. Model
# -----------------------------

cnn = nn.Sequential(
    nn.Conv2d(
        in_channels=1,
        out_channels=4,
        kernel_size=3,
        padding=1,
        stride=1
    ),
    nn.BatchNorm2d(4),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2),
    nn.Flatten(),
    nn.Linear(4 * 14 * 14, 32),
    nn.BatchNorm1d(32),
    nn.ReLU(),
    nn.Linear(32, 10)
)

# -----------------------------
# 4. Optimizer and loss
# -----------------------------

BATCH_SIZE = 64
LR = 1e-2
EPOCHS = 50

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(cnn.parameters(), lr=LR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn = cnn.to(device)

# -----------------------------
# 5. Training
# -----------------------------

for epoch in range(EPOCHS):
    start = time.perf_counter()

    cnn.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        # Forward
        logits = cnn(x)
        loss = criterion(logits, y)

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # SGD update
        optimizer.step()

        # Metrics
        batch_size = x.size(0)

        total_loss += loss.item() * batch_size

        predictions = logits.argmax(dim=1)

        correct += (predictions == y).sum().item()
        total += batch_size

    epoch_loss = total_loss / total
    epoch_acc = 100 * correct / total

    # -----------------------------
    # 6. Evaluation
    # -----------------------------

    cnn.eval()

    test_correct = 0

    with torch.no_grad():
        for x_test, y_test in test_loader:
            x_test = x_test.to(device)
            y_test = y_test.to(device)

            logits_test = cnn(x_test)

            predictions = logits_test.argmax(dim=1)

            test_correct += (predictions == y_test).sum().item()

    test_acc = 100 * test_correct / len(test_loader.dataset)

    elapsed = time.perf_counter() - start

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS} completed in {elapsed:.2f}s\n"
        f"Train Loss: {epoch_loss:.4f} | "
        f"Train Acc: {epoch_acc:.2f}% | "
        f"Test Acc: {test_acc:.2f}%\n",
        flush=True
    )