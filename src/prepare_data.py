"""Download and prepare the PatchCamelyon (PCam) 20,000-patch training subset and test set."""

import argparse
import io
import os
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

SEED = 42
TRAIN_SAMPLES = 20000

HF_BASE_URL = "https://huggingface.co/datasets/1aurent/PatchCamelyon/resolve/main/data"
FILES = {
    "train_0": "train-00000-of-00013-4717c3cf92578c96.parquet",
    "test_0": "test-00000-of-00002-bb04e6313f58efa0.parquet",
    "test_1": "test-00001-of-00002-3bfa172e8818685a.parquet",
}


def download_file(url: str, dest: Path) -> None:
    """Download a file with a progress bar if it does not already exist."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        tmp_path = dest.with_suffix(".tmp")
        with open(tmp_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                pbar.update(len(chunk))
        tmp_path.replace(dest)


def decode_parquet(parquet_path: Path, max_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read image bytes and binary labels from a HuggingFace PCam parquet shard."""
    table = pq.read_table(parquet_path)
    n_rows = len(table) if max_rows is None else min(len(table), max_rows)

    images_col = table["image"]
    labels_col = table["label"]

    x = np.empty((n_rows, 96, 96, 3), dtype=np.uint8)
    y = np.empty((n_rows,), dtype=np.int64)

    for i in tqdm(range(n_rows), desc=f"Decoding {parquet_path.name}", leave=False):
        img_entry = images_col[i].as_py()
        img_bytes = img_entry["bytes"] if isinstance(img_entry, dict) else img_entry
        with Image.open(io.BytesIO(img_bytes)) as img:
            x[i] = np.asarray(img.convert("RGB"), dtype=np.uint8)
        y[i] = int(labels_col[i].as_py())

    return x, y


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PCam 20k train subset and test set.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-samples", type=int, default=TRAIN_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    proc_dir = args.data_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_out_x = proc_dir / "train_x.npy"
    train_out_y = proc_dir / "train_y.npy"
    test_out_x = proc_dir / "test_x.npy"
    test_out_y = proc_dir / "test_y.npy"

    if all(p.exists() for p in [train_out_x, train_out_y, test_out_x, test_out_y]):
        print("[skip] Processed numpy arrays already exist in", proc_dir)
        return

    for key, fname in FILES.items():
        download_file(f"{HF_BASE_URL}/{fname}", raw_dir / fname)

    print("Decoding training shard...")
    x_train_full, y_train_full = decode_parquet(raw_dir / FILES["train_0"])

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(len(y_train_full))[: args.train_samples]
    x_train = x_train_full[indices]
    y_train = y_train_full[indices]

    print("Decoding test shards...")
    x_t0, y_t0 = decode_parquet(raw_dir / FILES["test_0"])
    x_t1, y_t1 = decode_parquet(raw_dir / FILES["test_1"])
    x_test = np.concatenate([x_t0, x_t1], axis=0)
    y_test = np.concatenate([y_t0, y_t1], axis=0)

    np.save(train_out_x, x_train)
    np.save(train_out_y, y_train)
    np.save(test_out_x, x_test)
    np.save(test_out_y, y_test)

    print(
        f"Saved train: {x_train.shape} (pos={y_train.sum()}/{len(y_train)}, "
        f"{100 * y_train.mean():.2f}%)"
    )
    print(
        f"Saved test:  {x_test.shape} (pos={y_test.sum()}/{len(y_test)}, "
        f"{100 * y_test.mean():.2f}%)"
    )


if __name__ == "__main__":
    main()
