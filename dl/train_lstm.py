import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# =====================================
# Load Data
# =====================================

interactions = pd.read_csv(
    "data/synthetic/interactions_drifted.csv"
)

interactions["timestamp"] = pd.to_datetime(
    interactions["timestamp"]
)

interactions = interactions.sort_values(
    by="timestamp"
)

# =====================================
# Categories
# =====================================

CATEGORIES = [
    "Tech",
    "Food",
    "Travel",
    "Movies",
    "Sports",
    "Finance",
    "Gaming",
    "Music",
    "Education",
    "Fashion",
    "Love",
    "Romance",
    "Relationships"
]

cat_to_idx = {
    cat: idx
    for idx, cat in enumerate(
        CATEGORIES
    )
}

idx_to_cat = {
    idx: cat
    for idx, cat in enumerate(
        CATEGORIES
    )
}

# =====================================
# Sequence Generation
# =====================================

SEQUENCE_LENGTH = 5

X = []
y = []

for user_id in interactions[
    "user_id"
].unique():

    user_df = interactions[
        interactions["user_id"]
        == user_id
    ]

    sequence = [
        cat_to_idx[c]
        for c in user_df["category"]
    ]

    if len(sequence) < (
        SEQUENCE_LENGTH + 1
    ):
        continue

    for i in range(
        len(sequence)
        - SEQUENCE_LENGTH
    ):

        X.append(
            sequence[
                i:i+SEQUENCE_LENGTH
            ]
        )

        y.append(
            sequence[
                i+SEQUENCE_LENGTH
            ]
        )

X = np.array(X)
y = np.array(y)

print(
    f"Training Samples: {len(X)}"
)

# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

# =====================================
# Dataset
# =====================================

class SequenceDataset(
    Dataset
):

    def __init__(
        self,
        X,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.long
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(
        self
    ):
        return len(
            self.X
        )

    def __getitem__(
        self,
        idx
    ):
        return (
            self.X[idx],
            self.y[idx]
        )

train_dataset = (
    SequenceDataset(
        X_train,
        y_train
    )
)

test_dataset = (
    SequenceDataset(
        X_test,
        y_test
    )
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128
)

# =====================================
# LSTM Model
# =====================================

class LSTMModel(
    nn.Module
):

    def __init__(
        self,
        num_categories
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            num_categories,
            32
        )

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            batch_first=True
        )

        self.fc = nn.Linear(
            64,
            num_categories
        )

    def forward(
        self,
        x
    ):

        x = self.embedding(
            x
        )

        output, _ = self.lstm(
            x
        )

        output = output[
            :, -1, :
        ]

        output = self.fc(
            output
        )

        return output

# =====================================
# Training
# =====================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    f"Using Device: {device}"
)

model = LSTMModel(
    len(CATEGORIES)
).to(device)

criterion = (
    nn.CrossEntropyLoss()
)

optimizer = (
    torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )
)

EPOCHS = 5

for epoch in range(
    EPOCHS
):

    model.train()

    total_loss = 0

    for X_batch, y_batch in (
        train_loader
    ):

        X_batch = X_batch.to(
            device
        )

        y_batch = y_batch.to(
            device
        )

        optimizer.zero_grad()

        outputs = model(
            X_batch
        )

        loss = criterion(
            outputs,
            y_batch
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item()
        )

    print(
        f"Epoch {epoch+1} "
        f"Loss={total_loss:.4f}"
    )

# =====================================
# Evaluation
# =====================================

model.eval()

predictions = []
actuals = []

with torch.no_grad():

    for X_batch, y_batch in (
        test_loader
    ):

        X_batch = X_batch.to(
            device
        )

        outputs = model(
            X_batch
        )

        preds = torch.argmax(
            outputs,
            dim=1
        )

        predictions.extend(
            preds.cpu()
            .numpy()
        )

        actuals.extend(
            y_batch.numpy()
        )

accuracy = accuracy_score(
    actuals,
    predictions
)

print(
    f"\nAccuracy: "
    f"{accuracy:.4f}"
)

# =====================================
# Save Model
# =====================================

torch.save(
    model.state_dict(),
    "artifacts/models/lstm_model.pth"
)

print(
    "\nModel Saved:"
)

print(
    "artifacts/models/lstm_model.pth"
)

# =====================================
# Example Prediction
# =====================================

sample = X_test[0]

sample_tensor = torch.tensor(
    np.array([sample]),
    dtype=torch.long
)

with torch.no_grad():

    output = model(
        sample_tensor
    )

    prediction = (
        torch.argmax(
            output,
            dim=1
        )
        .item()
    )

print(
    "\nExample Sequence:"
)

for idx in sample:

    print(
        idx_to_cat[idx],
        end=" -> "
    )

print(
    idx_to_cat[
        prediction
    ]
)