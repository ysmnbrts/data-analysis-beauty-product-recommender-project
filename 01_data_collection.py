"""
STEP 1: Data Collection
=========================
In this step we download and load real-world beauty product sales data.

Data source: Amazon Reviews 2023 (McAuley Lab, UC San Diego)
https://amazon-reviews-2023.github.io/
Category used: All_Beauty

This data maps directly onto the project requirements:
    - user_id        = a customer
    - parent_asin    = a product (beauty item)
    - rating (1-5)   = customer feedback/satisfaction with the product
    - product metadata = product info (title, category, price, etc.)

Note: if the automatic download fails due to a network error, you can
manually download the files from the links below and place them in data/:
    ratings : https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl
    meta    : https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_All_Beauty.jsonl
"""

import os
import json
import urllib.request
import pandas as pd

DATA_DIR = "data"
REVIEWS_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl"
META_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_All_Beauty.jsonl"

REVIEWS_PATH = os.path.join(DATA_DIR, "All_Beauty.jsonl")
META_PATH = os.path.join(DATA_DIR, "meta_All_Beauty.jsonl")

# To keep things runnable on a normal laptop, we cap how many rows we
# read from the (potentially large) raw file. The full dataset has
# ~701k reviews; this many rows is already plenty for a class project.
MAX_REVIEWS = 100_000


def download_file(url, path):
    """Download a file if it doesn't already exist."""
    if os.path.exists(path):
        print(f"Already exists: {path}")
        return
    print(f"Downloading {os.path.basename(path)} ...")
    urllib.request.urlretrieve(url, path)
    print(f"Done downloading {os.path.basename(path)}")


def download_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    download_file(REVIEWS_URL, REVIEWS_PATH)
    download_file(META_URL, META_PATH)


def load_ratings(max_rows=MAX_REVIEWS):
    """
    Load review/rating data from the jsonl file.
    We only keep the columns needed for the recommender system:
        user_id, item_id (parent_asin), rating, timestamp
    """
    rows = []
    with open(REVIEWS_PATH, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            record = json.loads(line)
            rows.append({
                "user_id": record.get("user_id"),
                "item_id": record.get("parent_asin"),
                "rating": record.get("rating"),
                "timestamp": record.get("timestamp"),
                "title_review": record.get("title"),
            })
    ratings = pd.DataFrame(rows)
    return ratings


def load_products(item_ids=None):
    """
    Load product metadata (name, category, price, average rating, etc.)
    If item_ids is provided, only keep products that appear in our
    ratings data (to reduce memory usage).
    """
    rows = []
    with open(META_PATH, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            pid = record.get("parent_asin")
            if item_ids is not None and pid not in item_ids:
                continue
            rows.append({
                "item_id": pid,
                "title": record.get("title"),
                "main_category": record.get("main_category"),
                "average_rating": record.get("average_rating"),
                "rating_number": record.get("rating_number"),
                "price": record.get("price"),
                "store": record.get("store"),
            })
    products = pd.DataFrame(rows)
    return products


if __name__ == "__main__":
    download_dataset()

    print("\nLoading ratings (this may take a moment)...")
    ratings = load_ratings()

    print("Loading product metadata...")
    unique_items = set(ratings["item_id"].unique())
    products = load_products(item_ids=unique_items)

    print("\nData summary:")
    print(f"Number of ratings: {len(ratings):,}")
    print(f"Number of customers: {ratings['user_id'].nunique():,}")
    print(f"Number of products: {products['item_id'].nunique():,}")

    print("\nSample of ratings data:")
    print(ratings.head())

    print("\nSample of products data:")
    print(products[["item_id", "title", "price"]].head())

    # Save clean CSVs for use in later steps
    ratings.to_csv(os.path.join(DATA_DIR, "ratings_clean.csv"), index=False)
    products.to_csv(os.path.join(DATA_DIR, "products_clean.csv"), index=False)
    print("\nSaved ratings_clean.csv and products_clean.csv to data/")
