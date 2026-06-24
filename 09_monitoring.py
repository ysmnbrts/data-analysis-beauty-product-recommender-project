"""
STEP 7: Optimization & Monitoring
=========================
The project brief asks for ongoing monitoring of the recommendation
system's performance, with improvements applied as customer behavior
changes and new data arrives. For a class project, we implement this
as a lightweight monitoring script that:

    1. Checks data health (sparsity, cold-start users/items with too
       few ratings to be recommended to reliably)
    2. Compares current model performance against the saved baseline
       from step 5 and flags any meaningful drop
    3. Summarizes the key optimization findings from the whole project
       (what worked, what didn't, and why) as a final report

In a real production system this script would typically be scheduled
to run automatically (e.g. daily/weekly) and send alerts; here we run
it on demand and print a clear report.
"""

import os
import pandas as pd

DATA_DIR = "data"
MODELS_DIR = "models"

# Thresholds used to flag potential problems
MIN_HEALTHY_SPARSITY_PCT = 0.5     # warn if sparsity drops below this (data too sparse)
MAX_HEALTHY_SPARSITY_PCT = 20.0    # warn if sparsity is unusually high (suspicious)
LOW_INTERACTION_THRESHOLD = 3       # users/items at or near the cold-start cutoff
F1_DROP_WARNING_PCT = 10.0          # warn if F1 drops by more than this % vs baseline


def check_data_health(ratings: pd.DataFrame):
    """Report on dataset sparsity and potential cold-start risk."""
    n_users = ratings["user_idx"].nunique()
    n_items = ratings["item_idx"].nunique()
    n_ratings = len(ratings)
    sparsity_pct = n_ratings / (n_users * n_items) * 100

    print("Data health check")
    print("-" * 50)
    print(f"Customers: {n_users:,}   Products: {n_items:,}   Ratings: {n_ratings:,}")
    print(f"Sparsity: {sparsity_pct:.4f}%")

    if sparsity_pct < MIN_HEALTHY_SPARSITY_PCT:
        print(f"WARNING: sparsity is very low (<{MIN_HEALTHY_SPARSITY_PCT}%). "
              "Models may struggle to find reliable patterns -- consider "
              "collecting more interaction data before deploying.")
    elif sparsity_pct > MAX_HEALTHY_SPARSITY_PCT:
        print(f"NOTE: sparsity is unusually high (>{MAX_HEALTHY_SPARSITY_PCT}%). "
              "Double check that filtering thresholds were applied correctly.")
    else:
        print("Sparsity is within a reasonable range for this dataset size.")

    user_counts = ratings.groupby("user_idx").size()
    item_counts = ratings.groupby("item_idx").size()

    cold_users = (user_counts <= LOW_INTERACTION_THRESHOLD).sum()
    cold_items = (item_counts <= LOW_INTERACTION_THRESHOLD).sum()

    print(f"\nCustomers with <= {LOW_INTERACTION_THRESHOLD} ratings: "
          f"{cold_users:,} ({cold_users / n_users * 100:.1f}% of all customers)")
    print(f"Products with <= {LOW_INTERACTION_THRESHOLD} ratings: "
          f"{cold_items:,} ({cold_items / n_items * 100:.1f}% of all products)")
    print("These customers/products are at risk of poor recommendations "
          "(the 'cold start' problem) and are good candidates for the "
          "content-based model rather than collaborative filtering.\n")


def check_model_performance(current_results_path, baseline_results_path=None):
    """
    Compare the current evaluation_results.csv (from step 5) against a
    saved baseline, if one exists. On the very first run there is no
    baseline yet, so this run's results become the new baseline.
    """
    print("Model performance check")
    print("-" * 50)

    if not os.path.exists(current_results_path):
        print("No evaluation_results.csv found -- run 07_evaluation.py first.")
        return

    current = pd.read_csv(current_results_path)
    print("Current results:")
    print(current.to_string(index=False))

    best_model_row = current.loc[current["f1_at_k"].idxmax()]
    print(f"\nBest performing model: {best_model_row['model']} "
          f"(F1@K = {best_model_row['f1_at_k']:.4f})")

    if baseline_results_path and os.path.exists(baseline_results_path):
        baseline = pd.read_csv(baseline_results_path)
        print("\nComparing against saved baseline...")
        merged = current.merge(baseline, on="model", suffixes=("_current", "_baseline"))
        for _, row in merged.iterrows():
            change_pct = (
                (row["f1_at_k_current"] - row["f1_at_k_baseline"])
                / row["f1_at_k_baseline"] * 100
                if row["f1_at_k_baseline"] > 0 else 0
            )
            flag = ""
            if change_pct < -F1_DROP_WARNING_PCT:
                flag = "  <- WARNING: significant drop, investigate!"
            print(f"   {row['model']:30s} F1 change: {change_pct:+.1f}%{flag}")
    else:
        print("\nNo baseline found yet -- saving this run as the new baseline "
              "for future comparisons.")
        current.to_csv(baseline_results_path, index=False)

    print()


def print_project_summary():
    """
    A short written summary of the key optimization decisions made
    throughout this project. Useful to paste directly into the final
    project report.
    """
    print("Project optimization summary")
    print("-" * 50)
    print("""
1. Data leakage fixed in evaluation (step 5):
   The first evaluation run trained User-CF / Item-CF / SVD on the
   FULL dataset (including test ratings), which made their scores
   look artificially strong. We rebuilt these models using only the
   training split so all four models are compared fairly.

2. Overfitting fixed in the deep learning model (step 4c):
   The first NCF run kept training for 20 epochs even though test
   RMSE stopped improving after epoch 5, so the final saved model was
   actually worse than an earlier checkpoint. We added early stopping
   (stop after 5 epochs with no improvement) and weight decay, and now
   the best-performing checkpoint is the one that gets saved.

3. Key finding -- simpler models can win on small data:
   With a fair comparison on train-only data, Item-Based CF achieved
   the best F1@5 among the four models, while NCF achieved the best
   RMSE. With only ~2,000 ratings and 1.7% matrix density, there isn't
   enough data for the deep learning model's extra flexibility to pay
   off over simpler similarity-based methods. On a larger production
   dataset (e.g. the full Amazon Beauty catalog with millions of
   ratings) we would expect NCF's advantage to grow.

4. Recommended next steps for further optimization:
   - Collect more ratings per customer/product before relying heavily
     on collaborative filtering (it needs density to work well).
   - For new ("cold start") customers or products, use the
     content-based model (step 4b) instead of collaborative filtering,
     since it only needs product text, not interaction history.
   - Consider a hybrid approach: blend Item-CF and Content-Based scores
     so cold-start cases still get reasonable recommendations.
   - Re-run 07_evaluation.py periodically as new ratings come in, and
     compare against the saved baseline using this script to catch any
     performance regressions early.
""")


if __name__ == "__main__":
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings_processed.csv"))

    check_data_health(ratings)

    current_results_path = os.path.join(MODELS_DIR, "evaluation_results.csv")
    baseline_results_path = os.path.join(MODELS_DIR, "evaluation_results_baseline.csv")
    check_model_performance(current_results_path, baseline_results_path)

    print_project_summary()
