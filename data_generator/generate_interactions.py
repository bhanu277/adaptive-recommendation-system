import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# =====================================
# Configuration
# =====================================

INTERACTIONS_PER_USER = 100

# =====================================
# Load Data
# =====================================

users = pd.read_csv(
    "data/synthetic/users.csv"
)

items = pd.read_csv(
    "data/synthetic/items.csv"
)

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
# Item Lookup
# =====================================

items_by_category = {}

for category in CATEGORIES:

    category_items = items[
        items["category"] == category
    ]

    items_by_category[category] = (
        category_items["item_id"]
        .tolist()
    )

# =====================================
# Generate Interactions
# =====================================

interactions = []

interaction_id = 1

start_date = datetime(
    2025,
    1,
    1
)

print("Generating interactions...")

for _, user in users.iterrows():

    user_id = int(
        user["user_id"]
    )

    probabilities = np.array([
        float(user[category])
        for category in CATEGORIES
    ])

    probabilities = (
        probabilities /
        probabilities.sum()
    )

    for _ in range(
        INTERACTIONS_PER_USER
    ):

        selected_category = (
            np.random.choice(
                CATEGORIES,
                p=probabilities
            )
        )

        item_id = random.choice(
            items_by_category[
                selected_category
            ]
        )

        action = np.random.choice(
            [
                "view",
                "like",
                "save",
                "share",
                "skip"
            ],
            p=[
                0.60,
                0.20,
                0.08,
                0.04,
                0.08
            ]
        )

        timestamp = (
            start_date
            + timedelta(
                minutes=random.randint(
                    0,
                    365 * 24 * 60
                )
            )
        )

        interactions.append({
            "interaction_id":
                interaction_id,
            "user_id":
                user_id,
            "item_id":
                int(item_id),
            "category":
                selected_category,
            "action":
                action,
            "timestamp":
                timestamp
        })

        interaction_id += 1

# =====================================
# Save
# =====================================

df = pd.DataFrame(
    interactions
)

os.makedirs(
    "data/synthetic",
    exist_ok=True
)

output_file = (
    "data/synthetic/interactions.csv"
)

df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 50)
print("Interactions Generated")
print("=" * 50)

print(
    f"Total Users: {len(users)}"
)

print(
    f"Interactions Per User: {INTERACTIONS_PER_USER}"
)

print(
    f"Total Interactions: {len(df)}"
)

print(
    f"Saved To: {output_file}"
)

print("\nSample:\n")
print(df.head())