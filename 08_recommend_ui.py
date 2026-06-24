"""
STEP 6: Recommendation System UI (Command-Line Interface)
=========================
A simple interactive command-line tool that lets you:
    1. Pick a customer (by index)
    2. See what that customer has already rated
    3. Choose which model to get recommendations from
    4. See the top-N recommended products with name, price, and score

Note: this UI uses the models trained on the FULL dataset (saved in
step 4), not the train-only versions used for evaluation in step 5.
A train/test split is only needed to fairly *measure* a model's
accuracy -- a real product should use all available data to generate
the best possible recommendations for users.
"""

import os
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz
import importlib.util

DATA_DIR = "data"
MODELS_DIR = "models"

TOP_N = 5


def load_ncf_class():
    """Load the NCF class definition from 06_deep_learning_ncf.py."""
    spec = importlib.util.spec_from_file_location("ncf_module", "06_deep_learning_ncf.py")
    ncf_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ncf_module)
    return ncf_module.NCF


def load_all_models(n_users, n_items):
    """Load every trained model and artifact saved in steps 4a-4c."""
    user_item_matrix = load_npz(os.path.join(MODELS_DIR, "user_item_matrix.npz"))
    user_sim = np.load(os.path.join(MODELS_DIR, "user_similarity.npy"))
    item_sim = np.load(os.path.join(MODELS_DIR, "item_similarity.npy"))
    svd_user_factors = np.load(os.path.join(MODELS_DIR, "svd_user_factors.npy"))
    svd_item_factors = np.load(os.path.join(MODELS_DIR, "svd_item_factors.npy"))
    content_sim = np.load(os.path.join(MODELS_DIR, "content_similarity.npy"))

    NCF = load_ncf_class()
    ncf_model = NCF(n_users, n_items)
    ncf_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "ncf_model.pt")))
    ncf_model.eval()

    return {
        "user_item_matrix": user_item_matrix,
        "user_sim": user_sim,
        "item_sim": item_sim,
        "svd_user_factors": svd_user_factors,
        "svd_item_factors": svd_item_factors,
        "content_sim": content_sim,
        "ncf_model": ncf_model,
    }


def get_already_rated(user_idx, ratings: pd.DataFrame):
    return set(ratings[ratings["user_idx"] == user_idx]["item_idx"].values)


def recommend_user_cf(user_idx, models, already_rated, n=TOP_N, top_k_neighbors=20):
    user_item_matrix = models["user_item_matrix"]
    user_sim = models["user_sim"]

    similarities = user_sim[user_idx].copy()
    similarities[user_idx] = -1
    neighbor_idx = np.argsort(similarities)[::-1][:top_k_neighbors]
    neighbor_weights = similarities[neighbor_idx]
    neighbor_ratings = user_item_matrix[neighbor_idx].toarray()
    scores = neighbor_weights @ neighbor_ratings
    scores /= (np.abs(neighbor_weights).sum() + 1e-9)

    scores[list(already_rated)] = -1
    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def recommend_item_cf(user_idx, models, already_rated, n=TOP_N):
    user_item_matrix = models["user_item_matrix"]
    item_sim = models["item_sim"]

    user_ratings = user_item_matrix[user_idx].toarray().flatten()
    scores = item_sim @ user_ratings
    scores /= (np.abs(item_sim).sum(axis=1) + 1e-9)

    scores[list(already_rated)] = -1
    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def recommend_svd(user_idx, models, already_rated, n=TOP_N):
    user_factors = models["svd_user_factors"]
    item_factors = models["svd_item_factors"]

    scores = user_factors[user_idx] @ item_factors.T
    scores[list(already_rated)] = -1
    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def recommend_ncf(user_idx, models, already_rated, n_items, n=TOP_N):
    model = models["ncf_model"]
    users = torch.tensor([user_idx] * n_items, dtype=torch.long)
    items = torch.tensor(range(n_items), dtype=torch.long)

    with torch.no_grad():
        scores = model(users, items).numpy()

    scores[list(already_rated)] = -1
    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def print_customer_history(user_idx, ratings, products):
    history = ratings[ratings["user_idx"] == user_idx].sort_values("rating", ascending=False)
    print(f"\nPurchase history for customer index {user_idx} ({len(history)} ratings):")
    if len(history) == 0:
        print("   (no ratings found)")
        return
    merged = history.merge(products[["item_idx", "title"]], on="item_idx", how="left")
    for _, row in merged.head(10).iterrows():
        title = row["title"] if pd.notna(row["title"]) else f"item_{row['item_idx']}"
        print(f"   rating={row['rating']:.0f}  {title}")
    if len(history) > 10:
        print(f"   ... and {len(history) - 10} more")


def print_recommendations(items, scores, products, model_name):
    print(f"\nTop {len(items)} recommendations using {model_name}:")
    for item_idx, score in zip(items, scores):
        row = products[products["item_idx"] == item_idx]
        title = row["title"].values[0] if len(row) and pd.notna(row["title"].values[0]) else f"item_{item_idx}"
        price = row["price"].values[0] if len(row) else None
        price_str = f"${price}" if price is not None and pd.notna(price) else "price n/a"
        print(f"   [score: {score:.3f}]  {title}  ({price_str})")


def main():
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings_processed.csv"))
    products = pd.read_csv(os.path.join(DATA_DIR, "products_processed.csv"))

    n_users = ratings["user_idx"].nunique()
    n_items = ratings["item_idx"].nunique()

    print("Loading trained models...")
    models = load_all_models(n_users, n_items)
    print(f"Ready. {n_users} customers, {n_items} products available.\n")

    while True:
        print("-" * 60)
        user_input = input(f"Enter a customer index (0-{n_users - 1}), or 'q' to quit: ").strip()
        if user_input.lower() == "q":
            print("Goodbye!")
            break

        try:
            user_idx = int(user_input)
            if not (0 <= user_idx < n_users):
                print(f"Please enter a number between 0 and {n_users - 1}.")
                continue
        except ValueError:
            print("Please enter a valid integer, or 'q' to quit.")
            continue

        print_customer_history(user_idx, ratings, products)
        already_rated = get_already_rated(user_idx, ratings)

        print("\nWhich model would you like recommendations from?")
        print("   1. Item-Based Collaborative Filtering")
        print("   2. User-Based Collaborative Filtering")
        print("   3. SVD (Matrix Factorization)")
        print("   4. NCF (Deep Learning)")
        choice = input("Enter 1-4: ").strip()

        if choice == "1":
            items, scores = recommend_item_cf(user_idx, models, already_rated)
            name = "Item-Based CF"
        elif choice == "2":
            items, scores = recommend_user_cf(user_idx, models, already_rated)
            name = "User-Based CF"
        elif choice == "3":
            items, scores = recommend_svd(user_idx, models, already_rated)
            name = "SVD (Matrix Factorization)"
        elif choice == "4":
            items, scores = recommend_ncf(user_idx, models, already_rated, n_items)
            name = "NCF (Deep Learning)"
        else:
            print("Invalid choice, defaulting to Item-Based CF.")
            items, scores = recommend_item_cf(user_idx, models, already_rated)
            name = "Item-Based CF"

        print_recommendations(items, scores, products, name)
        print()


if __name__ == "__main__":
    main()
