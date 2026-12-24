"""Train Random Forest baseline (LBP + colour histogram) and Small CNN on PCam."""

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from features import extract_features_batch
from model import SmallCNN, count_parameters

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PCamPatchDataset(Dataset):
    """In-memory PCam patch dataset with optional random flips and 90-deg rotations."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.labels = labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx]
        if self.augment:
            if random.random() < 0.5:
                img = np.fliplr(img)
            if random.random() < 0.5:
                img = np.flipud(img)
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k)
            img = np.ascontiguousarray(img)

        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        return tensor, torch.tensor(self.labels[idx], dtype=torch.float32)


def train_random_forest(
    x_train: np.ndarray, y_train: np.ndarray, proc_dir: Path, models_dir: Path, seed: int
) -> None:
    """Extract LBP + colour histogram features and train Random Forest baseline."""
    feat_path = proc_dir / "train_features.npy"
    if feat_path.exists():
        print(f"[cache] Loading cached training features from {feat_path}")
        feats = np.load(feat_path)
    else:
        feats = extract_features_batch(x_train, desc="Train LBP+Hist")
        np.save(feat_path, feats)

    print(f"Training Random Forest on {feats.shape[0]} samples x {feats.shape[1]} features...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(feats, y_train)

    rf_path = models_dir / "rf_baseline.joblib"
    joblib.dump(rf, rf_path)
    print(f"Saved Random Forest baseline to {rf_path}")


@torch.no_grad()
def eval_cnn_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    probs, targets = [], []
    for x_b, y_b in loader:
        x_b = x_b.to(device)
        logits = model(x_b)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        targets.append(y_b.numpy())
    y_prob = np.concatenate(probs)
    y_true = np.concatenate(targets)
    auc = float(roc_auc_score(y_true, y_prob))
    acc = float(accuracy_score(y_true, (y_prob >= 0.5).astype(int)))
    return auc, acc


def train_cnn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    models_dir: Path,
    results_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> None:
    """Train SmallCNN with an 18k/2k stratified train/val split."""
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=0.1, stratify=y_train, random_state=seed
    )

    train_ds = PCamPatchDataset(x_tr, y_tr, augment=True)
    val_ds = PCamPatchDataset(x_val, y_val, augment=False)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(dropout=0.3).to(device)
    print(f"Training SmallCNN ({count_parameters(model):,} params) on {device}...")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    history = []
    cnn_path = models_dir / "small_cnn.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x_b, y_b in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False):
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_b)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_auc, val_acc = eval_cnn_loader(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc, "val_acc": val_acc}
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"val_auc={val_auc:.4f} | val_acc={val_acc:.4f}"
        )

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), cnn_path)

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "cnn_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved best SmallCNN (val_auc={best_auc:.4f}) to {cnn_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RF baseline and SmallCNN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    args.models_dir.mkdir(parents=True, exist_ok=True)

    x_train = np.load(args.data_dir / "train_x.npy")
    y_train = np.load(args.data_dir / "train_y.npy")

    train_random_forest(x_train, y_train, args.data_dir, args.models_dir, args.seed)
    train_cnn(
        x_train,
        y_train,
        args.models_dir,
        args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
