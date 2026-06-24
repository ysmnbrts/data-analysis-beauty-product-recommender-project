"""
STEP 5: Model Evaluation
=========================
The project brief asks for Precision, Recall, and F1-Score, which are
normally designed for binary "relevant / not relevant" recommendations
rather than numeric 1-5 ratings. So we convert the problem:

    - A rating >= LIKE_THRESHOLD counts as "the customer liked it"
    - Precision@K  = of the top-K items we recommend, what fraction
                      did the customer actually like?
    - Recall@K     = of all items the customer actually liked, what
                      fraction did we manage to put in our top-K?
    - F1@K         = harmonic mean of Precision@K and Recall@K
    - RMSE         = how far off our predicted ratings are from the
                      true ratings (lower is better)

We evaluate all four models (User-CF, Item-CF, SVD, NCF) on the same
held-out test set so we can fairly compare them.
"""

import os
import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz

DATA_DIR = "data"
MODELS_DIR = "models"

LIKE_THRESHOLD = 4  # ratings >= this value count as "liked"
TOP_K = 5


def precision_recall_f1_at_k(recommended_items, liked_items, k=TOP_K):
    """
    Compute Precision@K, Recall@K, F1@K for a single customer.
        recommended_items : ranked list of item indices we recommend
        liked_items       : set of item indices the customer actually liked
    """
    top_k = recommended_items[:k]
    hits = len(set(top_k) & liked_items)

    precision = hits / k if k > 0 else 0
    recall = hits / len(liked_items) if len(liked_items) > 0 else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

    return precision, recall, f1


def evaluate_model(score_fn, test_df, train_liked_lookup, k=TOP_K):
    """
    Generic evaluation loop: for every customer in the test set,
    rank all items by score_fn(user_idx) and compute Precision/Recall/F1
    against the items that customer liked in the test set.

    score_fn(user_idx) must return a 1D array of scores, one per item.
    """
    precisions, recalls, f1s = [], [], []

    test_liked = (
        test_df[test_df["rating"] >= LIKE_THRESHOLD]
        .groupby("user_idx")["item_idx"]
        .apply(set)
    )

    for user_idx, liked_items in test_liked.items():
        if len(liked_items) == 0:
            continue

        scores = score_fn(user_idx)

        already_seen_in_train = train_liked_lookup.get(user_idx, set())
        scores = scores.copy()
        scores[list(already_seen_in_train)] = -np.inf

        ranked_items = np.argsort(scores)[::-1]

        p, r, f1 = precision_recall_f1_at_k(ranked_items, liked_items, k=k)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "precision_at_k": np.mean(precisions) if precisions else 0,
        "recall_at_k": np.mean(recalls) if recalls else 0,
        "f1_at_k": np.mean(f1s) if f1s else 0,
        "n_customers_evaluated": len(precisions),
    }


def compute_rmse(predictions, true_ratings):
    """Root Mean Squared Error between predicted and true ratings."""
    predictions = np.array(predictions)
    true_ratings = np.array(true_ratings)
    return float(np.sqrt(np.mean((predictions - true_ratings) ** 2)))


# ---------------------------------------------------------------------
# Score functions for each model (return a score for every item, given
# a user_idx). These mirror the recommend_* functions from steps 4a-4c.
# ---------------------------------------------------------------------

def make_user_cf_score_fn(user_item_matrix, user_sim, top_k_neighbors=20):
    def score_fn(user_idx):
        similarities = user_sim[user_idx].copy()
        similarities[user_idx] = -1
        neighbor_idx = np.argsort(similarities)[::-1][:top_k_neighbors]
        neighbor_weights = similarities[neighbor_idx]
        neighbor_ratings = user_item_matrix[neighbor_idx].toarray()
        weighted_scores = neighbor_weights @ neighbor_ratings
        weighted_scores /= (np.abs(neighbor_weights).sum() + 1e-9)
        return weighted_scores
    return score_fn


def make_item_cf_score_fn(user_item_matrix, item_sim):
    def score_fn(user_idx):
        user_ratings = user_item_matrix[user_idx].toarray().flatten()
        scores = item_sim @ user_ratings
        scores /= (np.abs(item_sim).sum(axis=1) + 1e-9)
        return scores
    return score_fn


def make_svd_score_fn(user_factors, item_factors):
    def score_fn(user_idx):
        return user_factors[user_idx] @ item_factors.T
    return score_fn


def make_ncf_score_fn(model, n_items):
    def score_fn(user_idx):
        model.eval()
        users = torch.tensor([user_idx] * n_items, dtype=torch.long)
        items = torch.tensor(range(n_items), dtype=torch.long)
        with torch.no_grad():
            scores = model(users, items).numpy()
        return scores
    return score_fn


if __name__ == "__main__":
    # We need the NCF model class definition to load its saved weights.
    # Since the filename starts with a digit, we can't "import" it the
    # normal way -- we load it directly from its file path instead.
    import importlib.util

    spec = importlib.util.spec_from_file_location("ncf_module", "06_deep_learning_ncf.py")
    ncf_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ncf_module)

    train_df = pd.read_csv(os.path.join(DATA_DIR, "train_split.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_split.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings_processed.csv"))

    n_users = ratings["user_idx"].nunique()
    n_items = ratings["item_idx"].nunique()

    # Items each customer already liked in TRAIN (so we don't "recommend"
    # something they already rated -- same logic used during training)
    train_liked_lookup = (
        train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    )

    # --- Rebuild User-CF / Item-CF / SVD using ONLY the training data ---
    # IMPORTANT: the saved models from step 4 were trained on the FULL
    # dataset (ratings_processed.csv), which includes the test ratings.
    # Evaluating them as-is would be unfair / leak test information, since
    # they would have already "seen" the test ratings during training --
    # unlike NCF, which only ever saw train_split.csv. To make a fair
    # comparison, we rebuild the user-item matrix, similarities, and SVD
    # factors here using only train_df.
    from scipy.sparse import csr_matrix
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.decomposition import TruncatedSVD

    print("Rebuilding User-CF / Item-CF / SVD on train-only data "
          "(for a fair comparison with NCF)...")

    user_item_matrix = csr_matrix(
        (train_df["rating"], (train_df["user_idx"], train_df["item_idx"])),
        shape=(n_users, n_items),
    )
    user_sim = cosine_similarity(user_item_matrix)
    item_sim = cosine_similarity(user_item_matrix.T)

    svd = TruncatedSVD(n_components=20, random_state=42)
    svd_user_factors = svd.fit_transform(user_item_matrix)
    svd_item_factors = svd.components_.T

    ncf_model = ncf_module.NCF(n_users, n_items)
    ncf_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "ncf_model.pt")))
    ncf_model.eval()

    # --- Build score functions for each model ---
    models = {
        "User-Based CF": make_user_cf_score_fn(user_item_matrix, user_sim),
        "Item-Based CF": make_item_cf_score_fn(user_item_matrix, item_sim),
        "SVD (Matrix Factorization)": make_svd_score_fn(svd_user_factors, svd_item_factors),
        "NCF (Deep Learning)": make_ncf_score_fn(ncf_model, n_items),
    }

    # --- Sanity check: print score statistics for one sample customer.
    # This helps catch bugs like "all scores nearly identical" (which
    # makes ranking effectively random even if RMSE looks fine). ---
    print("=" * 65)
    print("Sanity check: score distribution for customer index 0")
    print("=" * 65)
    for name, score_fn in models.items():
        sample_scores = score_fn(0)
        print(f"{name:30s} min={sample_scores.min():.4f}  max={sample_scores.max():.4f}  "
              f"std={sample_scores.std():.4f}")
    print()

    # --- Evaluate Precision/Recall/F1 for every model ---
    print("=" * 65)
    print(f"Precision@{TOP_K} / Recall@{TOP_K} / F1@{TOP_K}")
    print(f"('liked' = rating >= {LIKE_THRESHOLD})")
    print("=" * 65)

    results = []
    for name, score_fn in models.items():
        metrics = evaluate_model(score_fn, test_df, train_liked_lookup, k=TOP_K)
        metrics["model"] = name
        results.append(metrics)
        print(f"\n{name}:")
        print(f"   Precision@{TOP_K}: {metrics['precision_at_k']:.4f}")
        print(f"   Recall@{TOP_K}:    {metrics['recall_at_k']:.4f}")
        print(f"   F1@{TOP_K}:        {metrics['f1_at_k']:.4f}")
        print(f"   Customers evaluated: {metrics['n_customers_evaluated']}")

    # --- RMSE for the two models that predict actual rating values ---
    # (User-CF / Item-CF / SVD scores aren't true 1-5 rating predictions
    # in the same way NCF's are, but we can still compare SVD vs NCF
    # since both are trained to approximate the rating scale.)
    print("\n" + "=" * 65)
    print("RMSE on test set (rating prediction accuracy)")
    print("=" * 65)

    svd_score_fn = models["SVD (Matrix Factorization)"]
    ncf_score_fn = models["NCF (Deep Learning)"]

    svd_preds, ncf_preds, true_vals = [], [], []
    for _, row in test_df.iterrows():
        u, i, r = int(row["user_idx"]), int(row["item_idx"]), row["rating"]
        svd_preds.append(svd_score_fn(u)[i])
        ncf_preds.append(ncf_score_fn(u)[i])
        true_vals.append(r)

    print(f"SVD RMSE:  {compute_rmse(svd_preds, true_vals):.4f}")
    print(f"NCF RMSE:  {compute_rmse(ncf_preds, true_vals):.4f}")

    # --- Save results table ---
    results_df = pd.DataFrame(results)[["model", "precision_at_k", "recall_at_k", "f1_at_k", "n_customers_evaluated"]]
    results_df.to_csv(os.path.join(MODELS_DIR, "evaluation_results.csv"), index=False)
    print(f"\nSaved comparison table to '{MODELS_DIR}/evaluation_results.csv'")
