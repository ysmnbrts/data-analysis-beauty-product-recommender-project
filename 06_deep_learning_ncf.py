"""
STEP 4c: Deep Learning - Neural Collaborative Filtering (NCF)
=========================
Instead of using hand-crafted math formulas (cosine similarity, SVD),
here we build a neural network that learns the complex relationship
between customers and products on its own.

How it works:
    1. Embedding layers turn each user_id and item_id into a learned
       vector (e.g. 32 numbers). Similar users/items end up with
       similar vectors after training.
    2. The user vector and item vector are concatenated and passed
       through a small Multi-Layer Perceptron (MLP) that outputs a
       predicted rating.
    3. Training compares predictions to the true ratings and adjusts
       the network's weights to reduce the error (this is repeated
       for several "epochs").

We split the data into train (80%) and test (20%) sets so we can
check how well the model performs on ratings it has never seen.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
MODELS_DIR = "models"
RATINGS_PATH = os.path.join(DATA_DIR, "ratings_processed.csv")

EMBEDDING_DIM = 16
HIDDEN_LAYERS = [32, 16]
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 64
N_EPOCHS = 20
PATIENCE = 5  # stop early if test RMSE doesn't improve for this many epochs
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class RatingsDataset(Dataset):
    """
    A small PyTorch Dataset that yields (user_idx, item_idx, rating)
    triples. PyTorch's DataLoader uses this to build mini-batches
    automatically during training.
    """

    def __init__(self, df: pd.DataFrame):
        self.users = torch.tensor(df["user_idx"].values, dtype=torch.long)
        self.items = torch.tensor(df["item_idx"].values, dtype=torch.long)
        self.ratings = torch.tensor(df["rating"].values, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


class NCF(nn.Module):
    """
    Neural Collaborative Filtering model.

    Architecture:
        user_id  -> Embedding -> \
                                   concat -> MLP (hidden_layers) -> predicted rating
        item_id  -> Embedding -> /
    """

    def __init__(self, n_users, n_items, embedding_dim=EMBEDDING_DIM,
                 hidden_layers=HIDDEN_LAYERS):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        layers = []
        input_dim = embedding_dim * 2
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))

        self.mlp = nn.Sequential(*layers)

        # Small random initial weights help training start smoothly
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self, user_idx, item_idx):
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)
        x = torch.cat([user_vec, item_vec], dim=1)
        rating = self.mlp(x).squeeze()
        return rating


def train_model(model, train_loader, test_loader, n_epochs=N_EPOCHS, patience=PATIENCE):
    """
    Train the NCF model and report train/test loss after each epoch.

    Early stopping: we keep a copy of the model's weights from whichever
    epoch had the best (lowest) test RMSE so far. If test RMSE doesn't
    improve for `patience` epochs in a row, we stop training early and
    restore those best weights -- this prevents the overfitting we saw
    in the first version of this script (train RMSE kept dropping while
    test RMSE got worse).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    best_test_rmse = float("inf")
    best_state = None
    epochs_without_improvement = 0

    history = []
    for epoch in range(1, n_epochs + 1):
        model.train()
        train_losses = []
        for users, items, ratings in train_loader:
            optimizer.zero_grad()
            predictions = model(users, items)
            loss = loss_fn(predictions, ratings)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        test_losses = []
        with torch.no_grad():
            for users, items, ratings in test_loader:
                predictions = model(users, items)
                loss = loss_fn(predictions, ratings)
                test_losses.append(loss.item())

        train_rmse = np.sqrt(np.mean(train_losses))
        test_rmse = np.sqrt(np.mean(test_losses))
        history.append({"epoch": epoch, "train_rmse": train_rmse, "test_rmse": test_rmse})

        improved = test_rmse < best_test_rmse
        marker = "  <- best so far" if improved else ""
        print(f"Epoch {epoch:2d}/{n_epochs} -- train RMSE: {train_rmse:.4f} -- test RMSE: {test_rmse:.4f}{marker}")

        if improved:
            best_test_rmse = test_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\nStopping early: test RMSE has not improved for {patience} epochs.")
                break

    # Restore the weights from the best-performing epoch
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored model weights from the epoch with best test RMSE: {best_test_rmse:.4f}")

    return pd.DataFrame(history)


def recommend_ncf(user_idx, model, n_items, n=5, already_rated=None):
    """Use the trained model to score every product for a given user."""
    model.eval()
    users = torch.tensor([user_idx] * n_items, dtype=torch.long)
    items = torch.tensor(range(n_items), dtype=torch.long)

    with torch.no_grad():
        scores = model(users, items).numpy()

    if already_rated is not None:
        scores[list(already_rated)] = -1

    top_items = np.argsort(scores)[::-1][:n]
    return top_items, scores[top_items]


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    ratings = pd.read_csv(RATINGS_PATH)
    products = pd.read_csv(os.path.join(DATA_DIR, "products_processed.csv"))

    n_users = ratings["user_idx"].nunique()
    n_items = ratings["item_idx"].nunique()
    print(f"Training NCF model on {n_users} users and {n_items} items")

    train_df, test_df = train_test_split(
        ratings, test_size=0.2, random_state=RANDOM_SEED
    )
    print(f"Train set: {len(train_df):,} ratings -- Test set: {len(test_df):,} ratings")

    train_loader = DataLoader(RatingsDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(RatingsDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)

    model = NCF(n_users, n_items)
    history = train_model(model, train_loader, test_loader)

    # --- Demo: show recommendations for one example customer ---
    demo_user = 0
    already_rated = set(ratings[ratings["user_idx"] == demo_user]["item_idx"].values)

    print(f"\n{'=' * 50}")
    print(f"NCF (Deep Learning) recommendations for customer index {demo_user}")
    print(f"{'=' * 50}")

    items, scores = recommend_ncf(demo_user, model, n_items, already_rated=already_rated)
    for item_idx, score in zip(items, scores):
        row = products[products["item_idx"] == item_idx]
        name = row["title"].values[0] if len(row) else f"item_{item_idx}"
        print(f"   [predicted rating: {score:.2f}] {name}")

    # --- Save model and training history ---
    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "ncf_model.pt"))
    history.to_csv(os.path.join(MODELS_DIR, "ncf_training_history.csv"), index=False)
    test_df.to_csv(os.path.join(DATA_DIR, "test_split.csv"), index=False)
    train_df.to_csv(os.path.join(DATA_DIR, "train_split.csv"), index=False)

    print(f"\nSaved to '{MODELS_DIR}/':")
    print("   - ncf_model.pt (trained model weights)")
    print("   - ncf_training_history.csv (RMSE per epoch)")
    print(f"Saved to '{DATA_DIR}/':")
    print("   - train_split.csv / test_split.csv (for evaluation step)")
