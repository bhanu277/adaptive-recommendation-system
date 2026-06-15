import pandas as pd
import numpy as np
import os

# =====================================
# Configuration
# =====================================

NUM_USERS = 1000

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

USER_TYPES = [
    "Tech Enthusiast",
    "Food Explorer",
    "Traveler",
    "Movie Lover",
    "Sports Fan",
    "Finance Learner",
    "Gamer",
    "Music Lover",
    "Student",
    "Fashion Follower",
    "Relationship Seeker"
]

# =====================================
# Generate Users
# =====================================

users = []

for user_id in range(1, NUM_USERS + 1):

    # Random user type
    user_type = np.random.choice(USER_TYPES)

    # Generate preference distribution
    preferences = np.random.dirichlet(
        np.ones(len(CATEGORIES))
    )

    user = {
        "user_id": user_id,
        "user_type": user_type
    }

    for category, score in zip(
        CATEGORIES,
        preferences
    ):
        user[category] = round(float(score), 4)

    users.append(user)

# =====================================
# Save Dataset
# =====================================

df = pd.DataFrame(users)

os.makedirs(
    "data/synthetic",
    exist_ok=True
)

output_path = "data/synthetic/users.csv"

df.to_csv(
    output_path,
    index=False
)

print("=" * 50)
print("Users Dataset Generated Successfully")
print("=" * 50)
print(f"Total Users: {NUM_USERS}")
print(f"Total Categories: {len(CATEGORIES)}")
print(f"Saved To: {output_path}")
print("\nSample Data:\n")
print(df.head())