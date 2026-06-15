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
# Config
# ==========================

USER_ID = 1
SESSION_SIZE = 20

ACTION_WEIGHTS = {
    "view": 1,
    "like": 3,
    "save": 5,
    "share": 7,
    "skip": -2
}

# ==========================
# User Session
# ==========================

user_history = interactions[
    interactions["user_id"] == USER_ID
].copy()

user_history = user_history.sort_values(
    by="timestamp"
)

session = user_history.tail(
    SESSION_SIZE
)

print("\nRecent Session:\n")
print(
    session[
        ["category", "action"]
    ].tail(10)
)

# ==========================
# Score Session
# ==========================

session["score"] = (
    session["action"]
    .map(ACTION_WEIGHTS)
)

category_scores = (
    session
    .groupby("category")["score"]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\nSession Category Scores:\n")
print(category_scores)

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

print("\nRecommendations:\n")

print(
    recommendations[
        [
            "item_id",
            "title",
            "category"
        ]
    ]
)