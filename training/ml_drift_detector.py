import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score

# =====================================
# Load Data
# =====================================

interactions = pd.read_csv(
    "data/synthetic/interactions.csv"
)

# =====================================
# Configuration
# =====================================

WINDOW_SIZE = 20

# =====================================
# Build Training Dataset
# =====================================

X = []
y = []

users = interactions["user_id"].unique()

for user_id in users:

    user_history = interactions[
        interactions["user_id"] == user_id
    ].copy()

    user_history = user_history.sort_values(
        by="timestamp"
    )

    if len(user_history) < WINDOW_SIZE * 2:
        continue

    old_window = user_history.iloc[
        -(WINDOW_SIZE * 2):-WINDOW_SIZE
    ]

    recent_window = user_history.iloc[
        -WINDOW_SIZE:
    ]

    old_dist = (
        old_window["category"]
        .value_counts(normalize=True)
    )

    recent_dist = (
        recent_window["category"]
        .value_counts(normalize=True)
    )

    all_categories = set(
        old_dist.index
    ).union(
        set(recent_dist.index)
    )

    max_change = 0

    for category in all_categories:

        old_score = old_dist.get(
            category,
            0
        )

        new_score = recent_dist.get(
            category,
            0
        )

        change = abs(
            new_score - old_score
        )

        max_change = max(
            max_change,
            change
        )

    # Feature 1
    feature_max_change = max_change

    # Feature 2
    feature_unique_old = len(
        old_dist
    )

    # Feature 3
    feature_unique_recent = len(
        recent_dist
    )

    X.append([
        feature_max_change,
        feature_unique_old,
        feature_unique_recent
    ])

    # Label
    # Synthetic label

    if max_change > 0.25:
        y.append(1)
    else:
        y.append(0)

# =====================================
# Convert
# =====================================

X = np.array(X)
y = np.array(y)

print(
    f"Samples: {len(X)}"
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
# Train Model
# =====================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

# =====================================
# Evaluate
# =====================================

predictions = model.predict(
    X_test
)

print("\nAccuracy:\n")

print(
    accuracy_score(
        y_test,
        predictions
    )
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions
    )
)

# =====================================
# Example Prediction
# =====================================

sample = X_test[0]

prediction = model.predict(
    [sample]
)[0]

print("\nExample Prediction")

if prediction == 1:

    print(
        "Drift Detected"
    )

else:

    print(
        "No Drift"
    )