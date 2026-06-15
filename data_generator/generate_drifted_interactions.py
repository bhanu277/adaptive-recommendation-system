import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

# =====================================
# Config
# =====================================

INTERACTIONS_PER_USER = 100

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
# Load Data
# =====================================

users = pd.read_csv(
    "data/synthetic/users.csv"
)

items = pd.read_csv(
    "data/synthetic/items.csv"
)

drift_events = pd.read_csv(
    "data/synthetic/drift_events.csv"
)

# =====================================
# Drift Lookup
# =====================================

drift_lookup = {}

for _, row in drift_events.iterrows():

    drift_lookup[
        int(row["user_id"])
    ] = {
        "drift_day":
            int(row["drift_day"]),
        "old_interest":
            row["old_interest"],
        "new_interest":
            row["new_interest"]
    }

# =====================================
# Item Lookup
# =====================================

items_by_category = {}

for category in CATEGORIES:

    category_items = items[
        items["category"] == category
    ]

    items_by_category[
        category
    ] = category_items[
        "item_id"
    ].tolist()

# =====================================
# Generate
# =====================================

interactions = []

interaction_id = 1

start_date = datetime(
    2025,
    1,
    1
)

print(
    "Generating Drifted Interactions..."
)

for _, user in users.iterrows():

    user_id = int(
        user["user_id"]
    )

    base_probs = np.array([
        float(user[c])
        for c in CATEGORIES
    ])

    base_probs = (
        base_probs /
        base_probs.sum()
    )

    has_drift = (
        user_id
        in drift_lookup
    )

    for i in range(
        INTERACTIONS_PER_USER
    ):

        day = int(
            (i / INTERACTIONS_PER_USER)
            * 365
        )

        probs = base_probs.copy()

        if has_drift:

            drift_day = drift_lookup[
                user_id
            ]["drift_day"]

            new_interest = drift_lookup[
                user_id
            ]["new_interest"]

            if day >= drift_day:

                idx = CATEGORIES.index(
                    new_interest
                )

                probs[idx] += 5.0

                probs = (
                    probs /
                    probs.sum()
                )

        selected_category = (
            np.random.choice(
                CATEGORIES,
                p=probs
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
                days=day
            )
        )

        interactions.append({

            "interaction_id":
                interaction_id,

            "user_id":
                user_id,

            "item_id":
                item_id,

            "category":
                selected_category,

            "action":
                action,

            "day":
                day,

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

output_file = (
    "data/synthetic/"
    "interactions_drifted.csv"
)

df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 50)

print(
    "Drifted Interactions Generated"
)

print("=" * 50)

print(
    f"Total Interactions: "
    f"{len(df)}"
)

print(
    f"Saved To: "
    f"{output_file}"
)

print("\nSample:\n")

print(
    df.head()
)