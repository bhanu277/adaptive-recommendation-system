import pandas as pd

# =====================================
# Configuration
# =====================================

USER_ID = 983
WINDOW_SIZE = 20

# =====================================
# Load Data
# =====================================

interactions = pd.read_csv(
    "data/synthetic/interactions.csv"
)

# =====================================
# Get User History
# =====================================

user_history = interactions[
    interactions["user_id"] == USER_ID
].copy()

user_history = user_history.sort_values(
    by="timestamp"
)

print(f"\nTotal Interactions: {len(user_history)}")

if len(user_history) < WINDOW_SIZE * 2:
    print(
        "Not enough interactions for drift detection."
    )
    exit()

# =====================================
# Split Into Two Windows
# =====================================

old_window = user_history.iloc[
    -(WINDOW_SIZE * 2):-WINDOW_SIZE
]

recent_window = user_history.iloc[
    -WINDOW_SIZE:
]

# =====================================
# Category Distribution
# =====================================

old_distribution = (
    old_window["category"]
    .value_counts(normalize=True)
)

recent_distribution = (
    recent_window["category"]
    .value_counts(normalize=True)
)

all_categories = set(
    old_distribution.index
).union(
    set(recent_distribution.index)
)

print("\nCategory Changes\n")
print("-" * 40)

changes = []

for category in all_categories:

    old_score = old_distribution.get(
        category,
        0
    )

    new_score = recent_distribution.get(
        category,
        0
    )

    change = new_score - old_score

    changes.append(
        (
            category,
            old_score,
            new_score,
            change
        )
    )

changes = sorted(
    changes,
    key=lambda x: abs(x[3]),
    reverse=True
)

for c in changes:

    print(
        f"{c[0]:15} "
        f"Old={c[1]:.2f} "
        f"New={c[2]:.2f} "
        f"Change={c[3]:+.2f}"
    )

# =====================================
# Detect Drift
# =====================================

largest_change = changes[0]

if abs(largest_change[3]) > 0.30:

    print("\nDRIFT DETECTED")

    if largest_change[3] > 0:

        print(
            f"Growing Interest: "
            f"{largest_change[0]}"
        )

    else:

        print(
            f"Declining Interest: "
            f"{largest_change[0]}"
        )

else:

    print(
        "\nNo Significant Drift Detected"
    )