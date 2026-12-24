# Data Directory

Raw PatchCamelyon (PCam) files and cached subsets are excluded from Git via `.gitignore` (to stay well below GitHub's 50 MB file limit).

Run the preparation script from the repository root to download the 20,000 training patches and the official test set:

```bash
python src/prepare_data.py
```

Source: [PatchCamelyon (basveeling/pcam)](https://github.com/basveeling/pcam), mirrored in Parquet format via HuggingFace (`1aurent/PatchCamelyon`).
