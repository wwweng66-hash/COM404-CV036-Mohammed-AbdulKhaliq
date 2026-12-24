# Cancer Metastasis Detection in Histology Patches

- **Course:** COM404 — Computer Vision (Medical Imaging, Lectures L7 & L13)
- **Student:** Mohammed Abdulkhaliq Atiyah Rashid (محمد عبد الخالق عطيه راشد)
- **University:** Al-Farabi University — College of Engineering — Department of Computer Engineering (4th Year, Morning Study / الدراسة الصباحية)
- **Project Code:** `CV-036`
- **Report:** [report/report.pdf](report/report.pdf)

## Problem Description

This project automates the detection of metastatic breast cancer tissue in 96×96 H&E-stained lymph node histopathology patches. By comparing handcrafted texture/colour features (LBP + RGB colour histograms with Random Forest) against a lightweight Convolutional Neural Network (Small CNN) and Test-Time Augmentation (TTA), the pipeline assists pathologists in screening lymph node slides while minimizing missed tumor patches (False Negatives).

## Dataset

- **Name:** PatchCamelyon (PCam)
- **Official Repository:** [https://github.com/basveeling/pcam](https://github.com/basveeling/pcam)
- **Mirror Used for Automated Download:** HuggingFace (`1aurent/PatchCamelyon` Parquet shards)
- **Patch Size & Classes:** 96×96×3 RGB patches; binary label (`0` = normal tissue, `1` = metastatic tumor tissue in the central 32×32 region)
- **Sample Size & Split (`seed=42`):**
  - **Training Sample:** 20,000 patches (`10,016` positive / `50.08%`), split into `18,000` train and `2,000` validation patches (stratified) for CNN checkpoint selection.
  - **Test Set:** Full official test set of `32,768` patches (`16,377` positive / `49.98%`).

## Repository Structure

```text
COM404-CV036-Mohammed-Abdulkhaliq/
├── .gitignore
├── README.md
├── requirements.txt
├── data/                # Download instructions only (raw/processed data excluded)
├── src/
│   ├── prepare_data.py  # Downloads PCam shards and builds 20k train + 32,768 test arrays
│   ├── features.py      # 76-dim uniform LBP (P=8,R=1; P=16,R=2) + 16-bin RGB histograms
│   ├── model.py         # SmallCNN (4 conv blocks, 249,505 parameters)
│   ├── train.py         # Reproducible training (seed=42) for Random Forest & SmallCNN
│   ├── evaluate.py      # Test evaluation (RF, CNN, CNN+TTA), ROC plot, FN grid
│   └── generate_report.py # Generates 2-page A4 report/report.pdf
├── results/
│   ├── metrics.csv
│   ├── metrics.json
│   ├── cnn_history.json
│   ├── roc_curves.png
│   └── false_negatives.png
└── report/
    └── report.pdf
```

## How to Run

```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/wwweng66-hash/COM404-CV036-Mohammed-Abdulkhaliq.git
cd COM404-CV036-Mohammed-Abdulkhaliq

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Download and prepare the 20,000-patch training subset and 32,768-patch test set
python src/prepare_data.py

# 4. Train Random Forest baseline and Small CNN (seed=42)
python src/train.py

# 5. Evaluate RF, Small CNN, and Small CNN + TTA (flips) and generate plots/tables
python src/evaluate.py
```

## Results

Evaluated on the full official PCam test set (`n = 32,768`, `seed = 42`):

| Model | ROC-AUC | Accuracy | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (LBP + Colour Hist) | 0.8933 | 80.92% | 14,218 | 2,173 | 4,078 | 12,299 |
| Small CNN | 0.9188 | 83.02% | 14,441 | 1,950 | 3,613 | 12,764 |
| **Small CNN + TTA (Flips)** | **0.9198** | **83.13%** | **14,466** | **1,925** | **3,602** | **12,775** |

![ROC Curves Comparison](results/roc_curves.png)

Additional outputs in `results/`:
- [results/false_negatives.png](results/false_negatives.png) — 8 representative False Negative patches missed by Small CNN + TTA.
- [results/metrics.csv](results/metrics.csv) and [results/metrics.json](results/metrics.json) — full numerical evaluation summary.

## Attribution & AI Tools Disclosure

- **Dataset:** PatchCamelyon (PCam) by Bas Veeling et al. ([https://github.com/basveeling/pcam](https://github.com/basveeling/pcam)), derived from Camelyon16.
- **Libraries:** PyTorch, scikit-learn, scikit-image, NumPy, Pandas, PyArrow, Matplotlib, ReportLab.
- **AI Tools:** AI coding assistance was used to structure the Python modules, draft this README, and format the 2-page PDF report. All model training, test evaluations, metrics, and figures were executed and verified directly from the repository scripts.
