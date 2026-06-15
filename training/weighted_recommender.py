import pandas as pd

# ==========================
# Load Data
# ==========================

items = pd.read_csv(
    "data/synthetic/items.csv"
)

interactions = pd.read_csv(
    "data/synthetic/interactions.csv"
)

# ==========================
# Configuration
# ==========================

USER_ID = 1

ACTION_WEIGHTS = {
    "view": 1,
    "like": 3,
    "save": 5,
    "share": 7,
    "skip": -2
}

# ==========================
# User History
# ==========================

user_history = interactions[
    interactions["user_id"] == USER_ID
].copy()

# ==========================
# Score Interactions
# ==========================

user_history["score"] = (
    user_history["action"]
    .map(ACTION_WEIGHTS)
)

# ==========================
# Category Scores
# ==========================

category_scores = (
    user_history
    .groupby("category")["score"]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\nCategory Scores:\n")
print(category_scores)

# ==========================
# Top Categories
# ==========================

top_categories = (
    category_scores
    .head(3)
    .index
    .tolist()
)

# ==========================
# Candidate Items
# ==========================

seen_items = set(
    user_history["item_id"]
)

candidate_items = items[
    items["category"]
    .isin(top_categories)
]

candidate_items = candidate_items[
    ~candidate_items["item_id"]
    .isin(seen_items)
]

# ==========================
# Recommendations
# ==========================

recommendations = (
    candidate_items
    .sample(
        min(
            10,
            len(candidate_items)
        )
    )
)

print("\nRecommended Items:\n")

print(
    recommendations[
        [
            "item_id",
            "title",
            "category"
        ]
    ]
)