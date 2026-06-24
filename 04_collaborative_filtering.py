"""
STEP 4a: Collaborative Filtering
=========================
In this step we build two classic collaborative filtering approaches:
    1. User-Based CF: "customers similar to you also liked..."
    2. Item-Based CF: "products similar to what you liked..."

We also build a Matrix Factorization model (SVD) which extracts
hidden ("latent") patterns from the data and usually performs better
than plain similarity-based CF.

All trained artifacts (similarity matrices, SVD factors) are saved to
disk so the evaluation script (07_evaluation.py) and the recommendation
UI (08_recommend_ui.py) can reuse them without retraining.
"""

import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

DATA_DIR = "data"
MODELS_DIR = "models"
RATINGS_PATH = os.path.join(DATA_DIR, "ratings_processed.csv")

# Number of latent factors for SVD (a tunable hyperparameter)
SVD_N_COMPONENTS = 20


def build_user_item_matrix(ratings: pd.DataFrame):
    """
    Build a sparse User-Item matrix where rows = users, columns = items,
    and values = ratings (0 where no rating exists).
    """
    n_users = ratings["user_idx"].nunique()
    n_items = ratings["item_idx"].nunique()

    matrix = csr_matrix(
        (ratings["rating"], (ratings["user_idx"], ratings["item_idx"])),
        shape=(n_users, n_items),
    )
    print(f"Built user-item matrix: {n_users} users x {n_items} items")
    return matrix


def compute_user_similarity(user_item_matrix):
    """Cosine similarity between every pair of users."""
    print("Computing user-user similarity (User-Based CF)...")
    sim = cosine_similarity(user_item_matrix)
    return sim


def compute_item_similarity(user_item_matrix):
    """Cosine similarity between every pair of items."""
    print("Computing item-item similarity (Item-Based CF)...")
    sim = cosine_similarity(user_item_matrix.T)
    return sim


def recommend_user_based(user_idx, user_item_matrix, user_sim, n=5, top_k_neighbors=20):
    """
    Recommend items for a user by looking at the most similar users
    and aggregating the items they rated highly (that the target user
    has not rated yet).
    """
    similarities = user_sim[user_idx].copy()
    similarities[user_idx] = -1  # exclude the user themself

    neighbor_idx = np.argsort(similarities)[::-1][:top_k_neighbors]
    neighbor_weights = similarities[neighbor_idx]

    neighbor_ratings = user_item_matrix[neighbor_idx].toarray()
    weighted_scores = neighbor_weights @ neighbor_ratings
    weighted_scores /= (np.abs(neighbor_weights).sum() + 1e-9)

    already_rated = user_item_matrix[user_idx].toarray().flatten() > 0
    weighted_scores[already_rated] = -1

    top_items = np.argsort(weighted_scores)[::-1][:n]
    return top_items, weighted_scores[top_items]


def recommend_item_based(user_idx, user_item_matrix, item_sim, n=5):
    """
    Recommend items for a user by finding items similar to the ones
    they already rated highly, weighted by their own ratings.
    """
    user_ratings = user_item_matrix[user_idx].toarray().flatten()
    scores = item_sim @ user_ratings
    scores /= (np.abs(item_sim).sum(axis=1) + 1e-9)

    already_rated = user_ratings > 0
    scores[already_rated] = -1

    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def train_svd(user_item_matrix, n_components=SVD_N_COMPONENTS):
    """
    Matrix Factorization via Truncated SVD. Decomposes the user-item
    matrix into user_factors and item_factors, capturing latent
    (hidden) patterns such as "users who like natural/organic products".
    """
    print(f"Training SVD with {n_components} latent factors...")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(user_item_matrix)
    item_factors = svd.components_.T
    return user_factors, item_factors, svd


def recommend_svd(user_idx, user_factors, item_factors, user_item_matrix, n=5):
    """Recommend items for a user using the SVD latent factors."""
    scores = user_factors[user_idx] @ item_factors.T

    already_rated = user_item_matrix[user_idx].toarray().flatten() > 0
    scores[already_rated] = -1

    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    ratings = pd.read_csv(RATINGS_PATH)
    products = pd.read_csv(os.path.join(DATA_DIR, "products_processed.csv"))

    user_item_matrix = build_user_item_matrix(ratings)

    # --- User-Based CF ---
    user_sim = compute_user_similarity(user_item_matrix)

    # --- Item-Based CF ---
    item_sim = compute_item_similarity(user_item_matrix)

    # --- Matrix Factorization (SVD) ---
    user_factors, item_factors, svd_model = train_svd(user_item_matrix)

    # --- Demo: show recommendations for one example customer ---
    demo_user = 0
    print(f"\n{'=' * 50}")
    print(f"Demo recommendations for customer index {demo_user}")
    print(f"{'=' * 50}")

    def show_recs(title, items, scores):
        print(f"\n{title}:")
        for item_idx, score in zip(items, scores):
            row = products[products["item_idx"] == item_idx]
            name = row["title"].values[0] if len(row) else f"item_{item_idx}"
            print(f"   [{score:.3f}] {name}")

    items, scores = recommend_user_based(demo_user, user_item_matrix, user_sim)
    show_recs("User-Based CF recommendations", items, scores)

    items, scores = recommend_item_based(demo_user, user_item_matrix, item_sim)
    show_recs("Item-Based CF recommendations", items, scores)

    items, scores = recommend_svd(demo_user, user_factors, item_factors, user_item_matrix)
    show_recs("SVD (Matrix Factorization) recommendations", items, scores)

    # --- Save everything needed for later steps ---
    save_npz(os.path.join(MODELS_DIR, "user_item_matrix.npz"), user_item_matrix)
    np.save(os.path.join(MODELS_DIR, "user_similarity.npy"), user_sim)
    np.save(os.path.join(MODELS_DIR, "item_similarity.npy"), item_sim)
    np.save(os.path.join(MODELS_DIR, "svd_user_factors.npy"), user_factors)
    np.save(os.path.join(MODELS_DIR, "svd_item_factors.npy"), item_factors)

    print(f"\nSaved models to '{MODELS_DIR}/':")
    print("   - user_item_matrix.npz")
    print("   - user_similarity.npy")
    print("   - item_similarity.npy")
    print("   - svd_user_factors.npy")
    print("   - svd_item_factors.npy")
