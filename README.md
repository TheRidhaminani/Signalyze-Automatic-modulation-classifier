# 🔭 Automatic Modulation Classifier (AMC)
**Final Year Project | Deep Learning on RadioML 2016.10a**

---

## 📦 Dataset Download

| Version | Link | Size |
|---|---|---|
| **Original RML2016.10a** | http://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2 | ~640 MB |
| **Optimized (recommended)** | https://zenodo.org/records/18397070 | ~225 MB |

Download and place the `.pkl` file at: `data/raw/RML2016.10a.pkl`

---

## 📁 Folder Structure

```
amc_classifier/
├── README.md
├── requirements.txt
├── setup.py
├── run_pipeline.py                  ← Master pipeline runner
│
├── configs/
│   └── config.yaml                  ← All hyperparameters & settings
│
├── data/
│   ├── raw/
│   │   └── RML2016.10a.pkl          ← Place downloaded dataset here
│   └── processed/
│       ├── X_train.npy
│       ├── X_val.npy
│       ├── X_test.npy
│       ├── y_train.npy
│       ├── y_val.npy
│       ├── y_test.npy
│       └── label_encoder.pkl
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py                ← Load & parse .pkl dataset
│   │   └── preprocessor.py         ← Normalize, split, save arrays
│   ├── models/
│   │   ├── __init__.py
│   │   ├── cnn_lstm.py              ← CNN-LSTM hybrid model
│   │   ├── resnet.py                ← ResNet-based model
│   │   └── model_factory.py        ← Model selector
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              ← Training loop, callbacks
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py            ← Accuracy, confusion matrix, SNR plots
│   └── utils/
│       ├── __init__.py
│       ├── logger.py               ← Centralized logging setup
│       └── helpers.py              ← Seed, GPU check, misc utils
│
├── logs/
│   ├── pipeline.log                ← Master run log
│   └── training.log                ← Training epoch logs
│
├── checkpoints/
│   └── best_model.keras            ← Saved best model
│
├── results/
│   ├── plots/
│   │   ├── confusion_matrix.png
│   │   ├── accuracy_vs_snr.png
│   │   └── training_curves.png
│   └── reports/
│       └── classification_report.txt
│
├── notebooks/
│   └── exploration.ipynb           ← EDA notebook
│
└── tests/
    ├── test_loader.py
    ├── test_model.py
    └── test_preprocessor.py
```

---

## ⚙️ Setup & Installation

### Step 1 — Clone / create project
```bash
cd amc_classifier
```

### Step 2 — Create virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Download dataset
Download from one of the links above and place the pickle file:
```
data/raw/RML2016.10a.pkl
```

### Step 5 — Run full pipeline
```bash
python run_pipeline.py
```

This single command will:
1. ✅ Load & parse the dataset
2. ✅ Preprocess & split (train/val/test)
3. ✅ Build the CNN-LSTM model
4. ✅ Train with callbacks (early stopping, checkpoint, LR decay)
5. ✅ Evaluate & generate all plots
6. ✅ Save logs, reports, and model

---

## 🎯 Expected Results

| Metric | Target |
|---|---|
| Overall Accuracy | **≥ 90%** (high-SNR samples) |
| High-SNR (≥ 0 dB) Accuracy | ~92–95% |
| Low-SNR (< 0 dB) Accuracy | ~40–65% (expected due to noise) |

> **Note:** The full-dataset accuracy (across all SNR levels including -20 dB to -2 dB) typically reaches ~55–65% since very low SNR samples are nearly impossible to classify. The 90%+ target is achieved on samples with SNR ≥ 0 dB, which is standard practice in AMC literature.

---

## 🧠 Model Architecture

The default model is a **CNN-LSTM Hybrid**:
- 3× Conv1D layers with BatchNorm + Dropout
- 2× LSTM layers for temporal dependency
- 2× Dense layers + Softmax output
- ~500K parameters

---

## 📊 Outputs After Training

- `logs/pipeline.log` — Full pipeline execution log
- `logs/training.log` — Per-epoch training log
- `checkpoints/best_model.keras` — Best saved model
- `results/plots/confusion_matrix.png` — Per-class confusion matrix
- `results/plots/accuracy_vs_snr.png` — Accuracy plotted across SNR levels
- `results/plots/training_curves.png` — Loss & accuracy curves
- `results/reports/classification_report.txt` — Precision, recall, F1 per class
