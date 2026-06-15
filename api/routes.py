from fastapi import APIRouter
import torch
import pandas as pd

from api.model_loader import (
    model,
    CATEGORIES
)

RANKER_AVAILABLE = False

router = APIRouter()

# =====================================
# Home
# =====================================

@router.get("/")
def home():

    return {
        "message": "Adaptive Recommendation System API"
    }

# =====================================
# Health Check
# =====================================

@router.get("/health")
def health():

    return {
        "status": "ok"
    }

# =====================================
# Categories
# =====================================

@router.get("/categories")
def categories():

    return {
        "total_categories": len(CATEGORIES),
        "categories": CATEGORIES
    }

# =====================================
# Predict Next Interest
# =====================================

@router.get("/recommend/{user_id}")
def recommend(user_id: int):

    interactions = pd.read_csv(
        "data/synthetic/interactions_drifted.csv"
    )

    user_history = interactions[
        interactions["user_id"] == user_id
    ]

    if len(user_history) < 5:

        return {
            "error": "Not enough interactions"
        }

    user_history = user_history.sort_values(
        by="timestamp"
    )

    last_categories = (
        user_history["category"]
        .tail(5)
        .tolist()
    )

    category_to_idx = {
        cat: idx
        for idx, cat in enumerate(CATEGORIES)
    }

    sequence = [
        category_to_idx[c]
        for c in last_categories
    ]

    x = torch.tensor(
        [sequence],
        dtype=torch.long
    )

    with torch.no_grad():

        output = model(x)

        prediction = (
            torch.argmax(
                output,
                dim=1
            ).item()
        )

    predicted_category = (
        CATEGORIES[prediction]
    )

    return {

        "user_id": user_id,

        "last_categories":
            last_categories,

        "predicted_next_interest":
            predicted_category
    }

# =====================================
# Recommend Items
# =====================================

@router.get("/recommend-items/{user_id}")
def recommend_items(user_id: int):

    interactions = pd.read_csv(
        "data/synthetic/interactions_drifted.csv"
    )

    items = pd.read_csv(
        "data/synthetic/items.csv"
    )

    user_history = interactions[
        interactions["user_id"] == user_id
    ]

    if len(user_history) < 5:

        return {
            "error": "Not enough interactions"
        }

    user_history = user_history.sort_values(
        by="timestamp"
    )

    last_categories = (
        user_history["category"]
        .tail(5)
        .tolist()
    )

    category_to_idx = {
        cat: idx
        for idx, cat in enumerate(CATEGORIES)
    }

    sequence = [
        category_to_idx[c]
        for c in last_categories
    ]

    x = torch.tensor(
        [sequence],
        dtype=torch.long
    )

    with torch.no_grad():

        output = model(x)

        prediction = (
            torch.argmax(
                output,
                dim=1
            ).item()
        )

    predicted_category = (
        CATEGORIES[prediction]
    )

    # ==========================
    # Use Ranker If Available
    # ==========================

    if RANKER_AVAILABLE:

        recommended_items = rank_items(
            user_id=user_id,
            predicted_category=predicted_category,
            items_df=items,
            top_k=10
        )

        return {

            "user_id":
                user_id,

            "predicted_interest":
                predicted_category,

            "recommended_items":
                recommended_items[
                    "item_id"
                ].tolist(),

            "scores":
                recommended_items[
                    "score"
                ].round(4)
                .tolist()
        }

    # ==========================
    # Fallback
    # ==========================

    recommended_items = (
        items[
            items["category"]
            == predicted_category
        ]
        .head(10)
    )

    return {

        "user_id":
            user_id,

        "predicted_interest":
            predicted_category,

        "recommended_items":
            recommended_items[
                "item_id"
            ].tolist()
    }