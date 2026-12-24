"""Evaluate Random Forest, Small CNN, and Small CNN + TTA (flips) on PCam test set."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

from features import extract_features_batch
from model import SmallCNN
from train import PCamPatchDataset, SEED, set_seed


@torch.no_grad()
def predict_cnn(
    model: SmallCNN, loader: DataLoader, device: torch.device, use_tta: bool = False
) -> np.ndarray:
    """Predict probabilities, optionally averaging over 4 flip views (TTA)."""
    model.eval()
    all_probs = []
    for x_b, _ in tqdm(loader, desc="CNN+TTA" if use_tta else "CNN", leave=False):
        x_b = x_b.to(device)
        probs = torch.sigmoid(model(x_b))
        if use_tta:
            p_h = torch.sigmoid(model(torch.flip(x_b, dims=[3])))
            p_v = torch.sigmoid(model(torch.flip(x_b, dims=[2])))
            p_hv = torch.sigmoid(model(torch.flip(x_b, dims=[2, 3])))
            probs = (probs + p_h + p_v + p_hv) / 4.0
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_roc_curves(
    y_true: np.ndarray,
    preds: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Plot and save ROC comparison curves."""
    plt.figure(figsize=(6.8, 5.2), dpi=200)
    styles = {
        "Random Forest (LBP + Colour Hist)": ("#d95f02", "--"),
        "Small CNN": ("#1b9e77", "-."),
        "Small CNN + TTA (Flips)": ("#7570b3", "-"),
    }
    for name, y_prob in preds.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        color, ls = styles[name]
        auc_val = metrics[name]["auc"]
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", color=color, linestyle=ls, lw=2.0)

    plt.plot([0, 1], [0, 1], "k:", lw=1.0, label="Random Chance (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    plt.title("PCam Test Set ROC Curves (n = 32,768)", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_false_negatives(
    x_test: np.ndarray,
    y_true: np.ndarray,
    prob_tta: np.ndarray,
    prob_rf: np.ndarray,
    out_path: Path,
    n_show: int = 8,
) -> list[dict]:
    """Extract and save a grid of False Negative histology patches from CNN+TTA."""
    fn_indices = np.where((y_true == 1) & (prob_tta < 0.5))[0]
    # Sort by lowest predicted probability (most confident misses)
    order = np.argsort(prob_tta[fn_indices])
    selected = fn_indices[order[:n_show]]

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), dpi=200)
    fn_records = []
    for ax, idx in zip(axes.ravel(), selected):
        ax.imshow(x_test[idx])
        p_t = float(prob_tta[idx])
        p_r = float(prob_rf[idx])
        ax.set_title(f"Idx #{idx}\nCNN+TTA p={p_t:.3f} | RF p={p_r:.3f}", fontsize=8.5)
        ax.axis("off")
        fn_records.append({"test_index": int(idx), "cnn_tta_prob": p_t, "rf_prob": p_r})

    fig.suptitle(
        f"False Negative Examples (True = Tumor [1], Predicted = Normal [0], Total FN = {len(fn_indices)})",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    return fn_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate models and generate plots.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    x_test = np.load(args.data_dir / "test_x.npy")
    y_test = np.load(args.data_dir / "test_y.npy")

    # 1. Random Forest baseline
    feat_path = args.data_dir / "test_features.npy"
    if feat_path.exists():
        print(f"[cache] Loading cached test features from {feat_path}")
        test_feats = np.load(feat_path)
    else:
        test_feats = extract_features_batch(x_test, desc="Test LBP+Hist")
        np.save(feat_path, test_feats)

    rf = joblib.load(args.models_dir / "rf_baseline.joblib")
    prob_rf = rf.predict_proba(test_feats)[:, 1]

    # 2. Small CNN & Small CNN + TTA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallCNN(dropout=0.3).to(device)
    model.load_state_dict(torch.load(args.models_dir / "small_cnn.pt", map_location=device))

    test_ds = PCamPatchDataset(x_test, y_test, augment=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    prob_cnn = predict_cnn(model, test_loader, device, use_tta=False)
    prob_tta = predict_cnn(model, test_loader, device, use_tta=True)

    preds = {
        "Random Forest (LBP + Colour Hist)": prob_rf,
        "Small CNN": prob_cnn,
        "Small CNN + TTA (Flips)": prob_tta,
    }
    metrics = {name: compute_metrics(y_test, p) for name, p in preds.items()}

    # Save metrics CSV and JSON
    rows = []
    for name, m in metrics.items():
        rows.append({"Model": name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(args.results_dir / "metrics.csv", index=False)

    # Plots
    plot_roc_curves(y_test, preds, metrics, args.results_dir / "roc_curves.png")
    fn_records = plot_false_negatives(
        x_test, y_test, prob_tta, prob_rf, args.results_dir / "false_negatives.png"
    )

    with open(args.results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_test": int(len(y_test)),
                "n_test_pos": int(y_test.sum()),
                "metrics": metrics,
                "false_negative_samples": fn_records,
            },
            f,
            indent=2,
        )

    print("\n=== Test Set Results ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
