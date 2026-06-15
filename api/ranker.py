import pickle
import pandas as pd
import numpy as np

# =====================================
# Load Ranker
# =====================================

with open(
    "artifacts/models/recommendation_ranker.pkl",
    "rb"
) as f:

    ranker = pickle.load(f)

# =====================================
# Rank Items
# =====================================

def rank_items(
    user_id,
    predicted_category,
    items_df,
    top_k=10
):

    candidate_items = items_df[
        items_df["category"]
        == predicted_category
    ].copy()

    if len(candidate_items) == 0:

        return []

    # ---------------------------------
    # Create Features
    # ---------------------------------

    features = pd.DataFrame()

    features["user_id"] = [
        user_id
    ] * len(candidate_items)

    features["item_id"] = (
        candidate_items["item_id"]
        .values
    )

    # Dummy features
    # Replace later with
    # popularity, recency, CTR etc.

    features["interaction_count"] = (
        np.random.randint(
            1,
            100,
            len(candidate_items)
        )
    )

    features["popularity_score"] = (
        np.random.random(
            len(candidate_items)
        )
    )

    # ---------------------------------
    # Predict Ranking Score
    # ---------------------------------

    scores = ranker.predict_proba(
        features
    )[:, 1]

    candidate_items[
        "score"
    ] = scores

    candidate_items = (
        candidate_items
        .sort_values(
            by="score",
            ascending=False
        )
    )

    return (
        candidate_items
        .head(top_k)
    )