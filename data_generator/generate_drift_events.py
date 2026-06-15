import pandas as pd
import random
import os

users = pd.read_csv(
    "data/synthetic/users.csv"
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

drift_events = []

for _, user in users.iterrows():

    # 40% users experience drift
    if random.random() < 0.4:

        old_interest = max(
            CATEGORIES,
            key=lambda c: user[c]
        )

        possible_new = [
            c for c in CATEGORIES
            if c != old_interest
        ]

        new_interest = random.choice(
            possible_new
        )

        drift_day = random.randint(
            60,
            300
        )

        drift_events.append({
            "user_id": int(
                user["user_id"]
            ),
            "drift_day": drift_day,
            "old_interest": old_interest,
            "new_interest": new_interest
        })

df = pd.DataFrame(
    drift_events
)

os.makedirs(
    "data/synthetic",
    exist_ok=True
)

df.to_csv(
    "data/synthetic/drift_events.csv",
    index=False
)

print(
    f"Generated {len(df)} drift events"
)

print(df.head())