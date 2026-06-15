import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# =====================================
# Load Data
# =====================================

users = pd.read_csv(
    "data/synthetic/users.csv"
)

items = pd.read_csv(
    "data/synthetic/items.csv"
)

interactions = pd.read_csv(
    "data/synthetic/interactions.csv"
)

# =====================================
# Label Mapping
# =====================================

positive_actions = [
    "like",
    "save",
    "share"
]

interactions["label"] = (
    interactions["action"]
    .isin(
        positive_actions
    )
    .astype(int)
)

# =====================================
# Merge User Features
# =====================================

dataset = interactions.merge(
    users,
    on="user_id",
    how="left"
)

# =====================================
# Item Category Feature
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

for category in CATEGORIES:

    dataset[
        f"item_{category}"
    ] = (
        dataset["category"]
        == category
    ).astype(int)

# =====================================
# Features
# =====================================

feature_columns = (
    CATEGORIES
    +
    [
        f"item_{c}"
        for c in CATEGORIES
    ]
)

X = dataset[
    feature_columns
]

y = dataset[
    "label"
]

# =====================================
# Split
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
# Train
# =====================================

model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# =====================================
# Evaluate
# =====================================

preds = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    preds
)

print("\nAccuracy:")
print(accuracy)

# =====================================
# Save
# =====================================

import pickle

with open(
    "artifacts/models/recommendation_ranker.pkl",
    "wb"
) as f:

    pickle.dump(
        model,
        f
    )

print(
    "\nModel Saved"
)