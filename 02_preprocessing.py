"""
STEP 2: Data Preprocessing
=========================
In this step we prepare the raw data for modeling:
    1. Remove duplicate records
    2. Remove rows with missing critical values (empty rating, etc.)
    3. Filter out users/items with too few interactions (k-core filtering)
    4. Encode user_id and item_id as sequential integers (needed by models)
    5. Save the final cleaned data + the id mapping dictionaries
"""

import os
import pandas as pd

DATA_DIR = "data"
RATINGS_PATH = os.path.join(DATA_DIR, "ratings_clean.csv")
PRODUCTS_PATH = os.path.join(DATA_DIR, "products_clean.csv")

# Minimum number of ratings a user/item must have to be kept.
# Feel free to tune these based on the size of your data.
MIN_INTERACTIONS_USER = 3
MIN_INTERACTIONS_ITEM = 3


def remove_duplicates(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Remove fully duplicate records and keep only the latest rating
    a user gave a product (in case they rated it more than once).
    """
    before = len(ratings)
    ratings = ratings.sort_values("timestamp")
    ratings = ratings.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    after = len(ratings)
    print(f"Removed duplicates: {before:,} -> {after:,} rows")
    return ratings


def remove_missing(ratings: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with missing user_id, item_id, or rating."""
    before = len(ratings)
    ratings = ratings.dropna(subset=["user_id", "item_id", "rating"])
    after = len(ratings)
    print(f"Removed missing values: {before:,} -> {after:,} rows")
    return ratings


def k_core_filter(ratings: pd.DataFrame, min_user=MIN_INTERACTIONS_USER,
                   min_item=MIN_INTERACTIONS_ITEM) -> pd.DataFrame:
    """
    Iteratively remove users/items whose interaction count is below
    the threshold. We loop because removing one group can push the
    other group below the threshold too.
    """
    print(f"\nStarting k-core filtering (min {min_user} ratings per user, "
          f"min {min_item} ratings per item)")
    round_num = 1
    while True:
        before = len(ratings)

        user_counts = ratings["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user].index
        ratings = ratings[ratings["user_id"].isin(valid_users)]

        item_counts = ratings["item_id"].value_counts()
        valid_items = item_counts[item_counts >= min_item].index
        ratings = ratings[ratings["item_id"].isin(valid_items)]

        after = len(ratings)
        print(f"   Round {round_num}: {before:,} -> {after:,} rows")
        round_num += 1

        if after == before or after == 0:
            break

    return ratings


def encode_ids(ratings: pd.DataFrame):
    """
    Convert user_id and item_id (which are strings) into sequential
    integers 0..N-1. This is required for building the User-Item
    matrix and for deep learning models.
    """
    unique_users = ratings["user_id"].unique()
    unique_items = ratings["item_id"].unique()

    user_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
    item_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}

    ratings = ratings.copy()
    ratings["user_idx"] = ratings["user_id"].map(user_to_idx)
    ratings["item_idx"] = ratings["item_id"].map(item_to_idx)

    print(f"\nEncoded IDs: {len(user_to_idx):,} users, "
          f"{len(item_to_idx):,} items")

    return ratings, user_to_idx, item_to_idx


if __name__ == "__main__":
    print("Loading raw data...")
    ratings = pd.read_csv(RATINGS_PATH)
    products = pd.read_csv(PRODUCTS_PATH)
    print(f"Raw row count: {len(ratings):,}")

    # Cleaning steps
    ratings = remove_missing(ratings)
    ratings = remove_duplicates(ratings)
    ratings = k_core_filter(ratings)

    if len(ratings) == 0:
        raise SystemExit(
            "No data left after k-core filtering. "
            "Try lowering MIN_INTERACTIONS_USER / MIN_INTERACTIONS_ITEM."
        )

    # Encode IDs
    ratings, user_to_idx, item_to_idx = encode_ids(ratings)

    # Align the products table with the items that survived filtering
    products = products[products["item_id"].isin(item_to_idx.keys())].copy()
    products["item_idx"] = products["item_id"].map(item_to_idx)

    print("\nFinal summary after preprocessing:")
    print(f"Number of ratings: {len(ratings):,}")
    print(f"Number of customers: {ratings['user_idx'].nunique():,}")
    print(f"Number of products: {ratings['item_idx'].nunique():,}")
    print(f"Average rating: {ratings['rating'].mean():.2f}")
    print(f"Matrix sparsity: "
          f"{len(ratings) / (ratings['user_idx'].nunique() * ratings['item_idx'].nunique()) * 100:.4f}%")

    # Save outputs
    ratings.to_csv(os.path.join(DATA_DIR, "ratings_processed.csv"), index=False)
    products.to_csv(os.path.join(DATA_DIR, "products_processed.csv"), index=False)

    # Save the id mapping dictionaries for use in later steps (e.g. the UI)
    pd.DataFrame(list(user_to_idx.items()), columns=["user_id", "user_idx"]) \
        .to_csv(os.path.join(DATA_DIR, "user_mapping.csv"), index=False)
    pd.DataFrame(list(item_to_idx.items()), columns=["item_id", "item_idx"]) \
        .to_csv(os.path.join(DATA_DIR, "item_mapping.csv"), index=False)

    print("\nSaved processed files to data/:")
    print("   - ratings_processed.csv")
    print("   - products_processed.csv")
    print("   - user_mapping.csv")
    print("   - item_mapping.csv")
