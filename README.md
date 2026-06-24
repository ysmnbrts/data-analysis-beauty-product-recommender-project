# Cosmetic Product Recommender System

A Data Analysis course project — building a complete recommender system for cosmetic products
using real Amazon Beauty data (from the Amazon Reviews 2023 dataset,
McAuley Lab - UC San Diego), featuring three approaches:
1. Collaborative Filtering (classic)
2. Content-Based Filtering
3. Neural Collaborative Filtering with Deep Learning (PyTorch)

## About the Data

| Column | Role in Project |
|---|---|
| `user_id` | Customer |
| `item_id` (parent_asin) | Cosmetic product |
| `rating` (1 to 5) | Customer feedback / satisfaction |
| `title`, `price`, `main_category` | Product information |

## Installing Dependencies

```bash
pip install -r requirements.txt
```

## File Execution Order

| File | Description |
|---|---|
| `01_data_collection.py` | Download and load Amazon Beauty product data |
| `02_preprocessing.py` | Data cleaning and preparation for modeling |
| `03_eda.py` | Exploratory Data Analysis (charts and descriptive statistics) |
| `04_collaborative_filtering.py` | Collaborative Filtering model (User-based, Item-based, SVD) |
| `05_content_based.py` | Content-Based Filtering model (category, title) |
| `06_deep_learning_ncf.py` | Neural Collaborative Filtering model with PyTorch |
| `07_evaluation.py` | Model evaluation and comparison (RMSE, Precision, Recall, F1) |
| `08_recommend_ui.py` | Get recommendations for a specific customer via command line |
| `09_monitoring.py` | Data health checks, model quality drift monitoring, and project optimization summary |

Run each file in order using:

```bash
python 01_data_collection.py
```

## Key Project Findings

- The dataset was highly **sparse** (matrix density ~1.7%), which is completely normal for real-world recommender systems.
- After fixing Data Leakage in evaluation, **Item-Based Collaborative Filtering** achieved the best F1@5 score among all models.
- The **NCF (Deep Learning)** model, after fixing overfitting (with Early Stopping), achieved the best accuracy in predicting rating values (RMSE).
- With a dataset this small, simpler models (CF) can compete with or even outperform more complex ones (Deep Learning) — full details in the output of `09_monitoring.py`.

## Data Structure

- **User (user_id)** = Customer
- **Product (item_id)** = Cosmetic product (makeup, skincare, haircare, etc.)
- **Rating (1–5)** = Customer feedback / satisfaction with the product
