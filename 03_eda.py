"""
STEP 3: Exploratory Data Analysis (EDA)
=========================
In this step we explore the processed data to understand patterns
before building any models:
    1. Rating distribution (do most customers rate 5 stars?)
    2. Number of ratings per customer (most active customers)
    3. Number of ratings per product (most popular products)
    4. Long-tail distribution check (few products get most ratings)

All charts are saved as PNG files in the charts/ folder so you can
include them directly in your project report.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["axes.unicode_minus"] = False

DATA_DIR = "data"
CHARTS_DIR = "charts"
RATINGS_PATH = os.path.join(DATA_DIR, "ratings_processed.csv")
PRODUCTS_PATH = os.path.join(DATA_DIR, "products_processed.csv")


def plot_rating_distribution(ratings: pd.DataFrame):
    """Bar chart showing how many times each rating value (1-5) occurs."""
    counts = ratings["rating"].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    plt.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    plt.title("Rating Distribution")
    plt.xlabel("Rating value")
    plt.ylabel("Number of ratings")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "rating_distribution.png"), dpi=150)
    plt.close()
    print("Saved chart: rating_distribution.png")

    print("\nRating value counts:")
    print(counts)


def plot_ratings_per_customer(ratings: pd.DataFrame):
    """Histogram of how many ratings each customer gave."""
    counts = ratings.groupby("user_idx").size()

    plt.figure(figsize=(6, 4))
    plt.hist(counts, bins=30, color="#55A868")
    plt.title("Number of Ratings per Customer")
    plt.xlabel("Number of ratings")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "ratings_per_customer.png"), dpi=150)
    plt.close()
    print("Saved chart: ratings_per_customer.png")

    print(f"\nRatings per customer -> min: {counts.min()}, "
          f"max: {counts.max()}, mean: {counts.mean():.2f}")


def plot_ratings_per_product(ratings: pd.DataFrame):
    """Histogram of how many ratings each product received."""
    counts = ratings.groupby("item_idx").size()

    plt.figure(figsize=(6, 4))
    plt.hist(counts, bins=30, color="#C44E52")
    plt.title("Number of Ratings per Product")
    plt.xlabel("Number of ratings")
    plt.ylabel("Number of products")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "ratings_per_product.png"), dpi=150)
    plt.close()
    print("Saved chart: ratings_per_product.png")

    print(f"\nRatings per product -> min: {counts.min()}, "
          f"max: {counts.max()}, mean: {counts.mean():.2f}")


def plot_long_tail(ratings: pd.DataFrame):
    """
    Sorted bar chart of product popularity, showing the classic
    'long-tail' shape common in recommender system datasets:
    a few products are very popular, most are rarely rated.
    """
    counts = ratings.groupby("item_idx").size().sort_values(ascending=False)

    plt.figure(figsize=(7, 4))
    plt.plot(range(len(counts)), counts.values, color="#8172B2")
    plt.title("Product Popularity (Long-tail Distribution)")
    plt.xlabel("Product rank (most to least popular)")
    plt.ylabel("Number of ratings")
    plt.tight_layout()
    plt.savefig(os.path.join(CHARTS_DIR, "long_tail_distribution.png"), dpi=150)
    plt.close()
    print("Saved chart: long_tail_distribution.png")


def show_top_products(ratings: pd.DataFrame, products: pd.DataFrame, n=10):
    """Print the n most-rated products with their titles."""
    counts = ratings.groupby("item_idx").size().sort_values(ascending=False).head(n)
    top = counts.reset_index()
    top.columns = ["item_idx", "num_ratings"]
    top = top.merge(products[["item_idx", "title", "price"]], on="item_idx", how="left")

    print(f"\nTop {n} most-rated products:")
    print(top.to_string(index=False))


def show_top_customers(ratings: pd.DataFrame, n=10):
    """Print the n most active customers."""
    counts = ratings.groupby("user_idx").size().sort_values(ascending=False).head(n)
    print(f"\nTop {n} most active customers:")
    print(counts)


if __name__ == "__main__":
    os.makedirs(CHARTS_DIR, exist_ok=True)

    ratings = pd.read_csv(RATINGS_PATH)
    products = pd.read_csv(PRODUCTS_PATH)

    print("=" * 50)
    print("1. Rating distribution")
    print("=" * 50)
    plot_rating_distribution(ratings)

    print("\n" + "=" * 50)
    print("2. Ratings per customer")
    print("=" * 50)
    plot_ratings_per_customer(ratings)

    print("\n" + "=" * 50)
    print("3. Ratings per product")
    print("=" * 50)
    plot_ratings_per_product(ratings)

    print("\n" + "=" * 50)
    print("4. Long-tail distribution")
    print("=" * 50)
    plot_long_tail(ratings)

    print("\n" + "=" * 50)
    print("5. Top products and customers")
    print("=" * 50)
    show_top_products(ratings, products)
    show_top_customers(ratings)

    print(f"\nAll charts saved in the '{CHARTS_DIR}/' folder.")
