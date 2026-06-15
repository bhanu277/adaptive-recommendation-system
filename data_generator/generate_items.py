import pandas as pd
import random
import os

NUM_ITEMS_PER_CATEGORY = 400

CATEGORIES = {
    "Tech": [
        "Machine Learning",
        "Python Tutorial",
        "AI News",
        "Data Science",
        "Cloud Computing"
    ],
    "Food": [
        "Best Pizza",
        "Street Food",
        "Burger Review",
        "Restaurant Guide",
        "Healthy Recipes"
    ],
    "Travel": [
        "Goa Trip",
        "Travel Tips",
        "Mountain Adventure",
        "Beach Vacation",
        "Budget Travel"
    ],
    "Movies": [
        "Movie Review",
        "Top Films",
        "Cinema News",
        "Action Movies",
        "Romantic Movies"
    ],
    "Sports": [
        "Cricket Highlights",
        "Football Match",
        "Fitness Training",
        "Olympics",
        "Sports News"
    ],
    "Finance": [
        "Stock Market",
        "Investing Tips",
        "Personal Finance",
        "Mutual Funds",
        "Crypto News"
    ],
    "Gaming": [
        "Gaming Review",
        "Esports",
        "PC Gaming",
        "Mobile Games",
        "Game Strategy"
    ],
    "Music": [
        "Music Trends",
        "Top Songs",
        "Concert Review",
        "Playlist Ideas",
        "New Album"
    ],
    "Education": [
        "Study Tips",
        "Career Advice",
        "Online Courses",
        "Exam Preparation",
        "Learning Hacks"
    ],
    "Fashion": [
        "Fashion Trends",
        "Style Guide",
        "Outfit Ideas",
        "Men Fashion",
        "Women Fashion"
    ],
    "Love": [
        "Love Quotes",
        "Love Story",
        "Dating Advice",
        "Couple Goals",
        "Love Psychology"
    ],
    "Romance": [
        "Romantic Date",
        "Romantic Movies",
        "Romantic Messages",
        "Relationship Moments",
        "Romantic Travel"
    ],
    "Relationships": [
        "Relationship Advice",
        "Communication Tips",
        "Healthy Relationships",
        "Breakup Recovery",
        "Trust Building"
    ]
}

items = []

item_id = 1

for category, topics in CATEGORIES.items():

    for _ in range(NUM_ITEMS_PER_CATEGORY):

        topic = random.choice(topics)

        items.append({
            "item_id": item_id,
            "category": category,
            "title": f"{topic} #{item_id}",
            "description": f"Content related to {topic}",
        })

        item_id += 1

df = pd.DataFrame(items)

os.makedirs(
    "data/synthetic",
    exist_ok=True
)

df.to_csv(
    "data/synthetic/items.csv",
    index=False
)

print("=" * 50)
print("Items Dataset Generated Successfully")
print("=" * 50)
print(f"Total Items: {len(df)}")
print(df.head())