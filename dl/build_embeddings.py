import pandas as pd
import numpy as np
import os

# =====================================
# Load Data
# =====================================

users = pd.read_csv(
    "data/synthetic/users.csv"
)

items = pd.read_csv(
    "data/synthetic/items.csv"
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

# =====================================
# User Embeddings
# =====================================

user_embeddings = {}

for _, row in users.iterrows():

    user_id = int(
        row["user_id"]
    )

    embedding = np.array([
        float(row[cat])
        for cat in CATEGORIES
    ])

    user_embeddings[user_id] = embedding

# =====================================
# Item Embeddings
# =====================================

item_embeddings = {}

for _, row in items.iterrows():

    item_id = int(
        row["item_id"]
    )

    category = row["category"]

    embedding = np.zeros(
        len(CATEGORIES)
    )

    category_index = (
        CATEGORIES.index(
            category
        )
    )

    embedding[
        category_index
    ] = 1.0

    item_embeddings[item_id] = embedding

# =====================================
# Save
# =====================================

os.makedirs(
    "artifacts/user_embeddings",
    exist_ok=True
)

os.makedirs(
    "artifacts/item_embeddings",
    exist_ok=True
)

np.save(
    "artifacts/user_embeddings/user_embeddings.npy",
    user_embeddings
)

np.save(
    "artifacts/item_embeddings/item_embeddings.npy",
    item_embeddings
)

print("=" * 50)
print("Embeddings Generated")
print("=" * 50)

print(
    f"Users: {len(user_embeddings)}"
)

print(
    f"Items: {len(item_embeddings)}"
)

print(
    f"Embedding Dimension: {len(CATEGORIES)}"
)

sample_user = list(
    user_embeddings.keys()
)[0]

print("\nSample User:")

print(
    user_embeddings[
        sample_user
    ]
)