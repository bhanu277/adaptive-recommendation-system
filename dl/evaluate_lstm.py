import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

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
    for idx, cat in enumerate(CATEGORIES)
}

idx_to_cat = {
    idx: cat
    for idx, cat in enumerate(CATEGORIES)
}

# =====================================
# Load Data
# =====================================

interactions = pd.read_csv(
    "data/synthetic/interactions.csv"
)

interactions["timestamp"] = pd.to_datetime(
    interactions["timestamp"]
)

interactions = interactions.sort_values(
    by="timestamp"
)

# =====================================
# Build Sequences
# =====================================

SEQUENCE_LENGTH = 5

X = []
y = []

for user_id in interactions["user_id"].unique():

    user_df = interactions[
        interactions["user_id"] == user_id
    ]

    sequence = [
        cat_to_idx[c]
        for c in user_df["category"]
    ]

    for i in range(
        len(sequence)
        - SEQUENCE_LENGTH
    ):
        X.append(
            sequence[i:i+SEQUENCE_LENGTH]
        )

        y.append(
            sequence[i+SEQUENCE_LENGTH]
        )

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

# =====================================
# Model
# =====================================

class LSTMModel(nn.Module):

    def __init__(self, num_categories):

        super().__init__()

        self.embedding = nn.Embedding(
            num_categories,
            32
        )

        self.lstm = nn.LSTM(
            32,
            64,
            batch_first=True
        )

        self.fc = nn.Linear(
            64,
            num_categories
        )

    def forward(self, x):

        x = self.embedding(x)

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output)

# =====================================
# Load Model
# =====================================

device = "cpu"

model = LSTMModel(
    len(CATEGORIES)
)

model.load_state_dict(
    torch.load(
        "artifacts/models/lstm_model.pth",
        map_location=device
    )
)

model.eval()

# =====================================
# Predict
# =====================================

predictions = []

with torch.no_grad():

    for sequence in X_test:

        tensor = torch.tensor(
            [sequence],
            dtype=torch.long
        )

        output = model(tensor)

        pred = torch.argmax(
            output,
            dim=1
        ).item()

        predictions.append(pred)

# =====================================
# Metrics
# =====================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(accuracy)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)
