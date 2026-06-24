"""
STEP 4b: Content-Based Filtering
=========================
Unlike collaborative filtering (which only looks at customer behavior),
content-based filtering looks at the products themselves. The idea:
"if you liked this product, you'll probably like similar products"
based on shared textual/categorical features (title, category).

This approach helps with the "cold start" problem: a brand-new product
with zero ratings can still be recommended, because we only need its
text description -- not any interaction history.

Method:
    1. Combine product title + category into one text field
    2. Convert text into TF-IDF vectors (weights rare/important words higher)
    3. Compute cosine similarity between all product vectors
    4. Recommend products similar to ones a customer already rated highly
"""

import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"
MODELS_DIR = "models"
RATINGS_PATH = os.path.join(DATA_DIR, "ratings_processed.csv")
PRODUCTS_PATH = os.path.join(DATA_DIR, "products_processed.csv")


def build_content_text(products: pd.DataFrame) -> pd.Series:
    """
    Combine the textual fields we want the model to learn from into a
    single string per product. Missing values are replaced with "".
    """
    title = products["title"].fillna("")
    category = products["main_category"].fillna("")
    store = products["store"].fillna("")
    combined = title + " " + category + " " + store
    return combined


def compute_tfidf_similarity(text_data: pd.Series):
    """
    Fit a TF-IDF vectorizer on the product text and compute the
    cosine similarity between every pair of products.
    """
    print("Fitting TF-IDF vectorizer on product text...")
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(text_data)
    print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")

    print("Computing product-product content similarity...")
    similarity = cosine_similarity(tfidf_matrix)
    return similarity, vectorizer


def recommend_similar_products(item_idx, similarity_matrix, products: pd.DataFrame, n=5):
    """Return the n products most similar (by content) to a given product."""
    scores = similarity_matrix[item_idx].copy()
    scores[item_idx] = -1  # exclude the product itself

    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


def recommend_for_customer(user_idx, ratings: pd.DataFrame, similarity_matrix, n=5, top_liked=3):
    """
    Content-based recommendation for a customer:
    1. Find the customer's top-rated products
    2. Average the content-similarity scores of those products
    3. Recommend the highest-scoring products the customer hasn't rated yet
    """
    customer_ratings = ratings[ratings["user_idx"] == user_idx]
    if len(customer_ratings) == 0:
        return [], []

    liked_items = customer_ratings.sort_values("rating", ascending=False) \
        .head(top_liked)["item_idx"].values

    scores = similarity_matrix[liked_items].mean(axis=0)

    already_rated = customer_ratings["item_idx"].values
    scores[already_rated] = -1

    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    ratings = pd.read_csv(RATINGS_PATH)
    products = pd.read_csv(PRODUCTS_PATH).sort_values("item_idx").reset_index(drop=True)

    content_text = build_content_text(products)
    similarity_matrix, vectorizer = compute_tfidf_similarity(content_text)

    # --- Demo 1: products similar to a specific product ---
    demo_item = 0
    demo_title = products.loc[products["item_idx"] == demo_item, "title"].values[0]
    print(f"\n{'=' * 50}")
    print(f"Products similar to: {demo_title}")
    print(f"{'=' * 50}")

    items, scores = recommend_similar_products(demo_item, similarity_matrix, products)
    for item_idx, score in zip(items, scores):
        row = products[products["item_idx"] == item_idx]
        name = row["title"].values[0] if len(row) else f"item_{item_idx}"
        print(f"   [{score:.3f}] {name}")

    # --- Demo 2: content-based recommendations for a customer ---
    demo_user = 0
    print(f"\n{'=' * 50}")
    print(f"Content-based recommendations for customer index {demo_user}")
    print(f"{'=' * 50}")

    items, scores = recommend_for_customer(demo_user, ratings, similarity_matrix)
    for item_idx, score in zip(items, scores):
        row = products[products["item_idx"] == item_idx]
        name = row["title"].values[0] if len(row) else f"item_{item_idx}"
        print(f"   [{score:.3f}] {name}")

    # --- Save for later steps ---
    np.save(os.path.join(MODELS_DIR, "content_similarity.npy"), similarity_matrix)
    print(f"\nSaved content_similarity.npy to '{MODELS_DIR}/'")
