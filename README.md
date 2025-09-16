# Brain Tumor MRI Classifier (PyTorch)

**Author:** Sayandeep Dutta — CSE Final Year, KIIT University  
**Tasks:** Multiclass MRI image classification — `glioma`, `meningioma`, `pituitary`, `no_tumor`  
**Hardware:** Tested on Windows 11, RTX 4070 (Laptop), CUDA 12.x drivers  
**Python:** 3.11  
**Torch:** 2.8.x (CUDA 12.8 build)

---

## 🔍 Overview

This repository implements an end-to-end deep learning pipeline for brain tumor MRI image classification.  
It covers **data preprocessing**, **EDA**, **transfer learning** (ConvNeXt-Tiny), **training**, **evaluation**, **explainability** (Grad-CAM), **model export (ONNX)**, and an **interactive upload→predict** widget in the notebook.

Key ideas:

- Clean folder-based dataset ingestion (mixed `.jpg`/`.png`)
- Stratified Train/Val/Test splits
- Light and MRI-friendly augmentations (torchvision)
- Class-imbalance handling via weighted CrossEntropy
- Metrics: macro F1 (via classification report), Confusion Matrix, One-vs-Rest ROC/PR curves
- Grad-CAM overlays to visualize model attention
- Saved best checkpoint and ONNX export for portability

---

## 📁 Dataset Layout

Place your dataset under `data/brain_tumor_dataset/` with **four folders**:

data/brain_tumor_dataset/
├── glioma/
├── meningioma/
├── pituitary/
└── no_tumor/


Files can be `.jpg` or `.png`. The notebook will scan and build a manifest automatically.

> **Note:** The repository’s `.gitignore` excludes `data/`, so you don’t accidentally push images to GitHub.

---

## 🗂️ Project Structure

brain-tumor-classifier/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│ └── 01_brain_tumor_classifier.ipynb
├── src/
│ ├── init.py
│ ├── config.py
│ ├── data_utils.py
│ ├── dataset.py
│ ├── model.py
│ ├── train_utils.py
│ ├── eval_utils.py
│ └── cam.py
├── models/ # best_model.pt, model.onnx (ignored by git by default)
├── outputs/
│ ├── figures/ # EDA plots, CM, ROC/PR, Grad-CAM overlays
│ └── metrics/ # training curve JSON, classification report, manifests
└── data/
└── brain_tumor_dataset/...


---

## ⚙️ Environment Setup (venv + Jupyter)

> Windows PowerShell commands shown. Run them in the repo root.

```powershell
python -m venv .venv
.venv\Scripts\activate

# Torch (GPU) already installed? If not, install a CUDA build suitable for your system:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

python -m pip install --upgrade pip setuptools wheel
pip install pandas scikit-learn matplotlib seaborn opencv-python pillow tqdm torchmetrics einops onnx onnxruntime-gpu
pip install jupyter jupyterlab ipykernel
python -m ipykernel install --user --name=btmri-venv --display-name "btmri-venv"

🚀 Quickstart

Put data under data/brain_tumor_dataset/ (four folders).

Launch Jupyter:

jupyter lab


Open notebooks/01_brain_tumor_classifier.ipynb and pick the btmri-venv kernel.

Run cells in order:

Scan + EDA (class counts, sample grids, intensity hist)

Stratified splits + manifests saved

Train/Val with early stopping (best checkpoint saved)

Test metrics (CM, report, ROC/PR)

Export models/model.onnx

Sample predictions + Grad-CAM overlays

Interactive upload→predict widget (Cell “15 — Interactive Upload → Predict”)

🧠 Model

Backbone: torchvision.models.convnext_tiny (pretrained), final layer replaced to 4-way logits

Loss: Class-weighted CrossEntropy (weights = inverse frequency from the training split)

Optimizer: AdamW (lr=3e-4, weight_decay=1e-4)

Schedule: Cosine annealing

Mixed Precision: Enabled (AMP) for speed on RTX 4070

Early Stopping: Patience = 5 (by Val ACC)

Hyperparameters live in src/config.py.

📊 Outputs & Where to Find Them

Best checkpoint: models/best_model.pt

ONNX export: models/model.onnx

Training curves: outputs/metrics/train_history.json

Classification report (per-class PR/REC/F1): outputs/metrics/classification_report.json

Confusion matrix: outputs/figures/confusion_matrix.png

ROC / PR curves (OvR): outputs/figures/ovr_roc.png, outputs/figures/ovr_pr.png

Grad-CAM samples: outputs/figures/gradcam_samples.png

These are created when you run the corresponding notebook cells.

🖼️ Interactive Upload → Predict (Notebook)

The notebook includes a widget cell:

Upload an MRI image

Get predicted class + probability bar chart

Optional Grad-CAM heatmap overlay to visualize model focus

This is useful to sanity-check the model on new images.

🔧 Customization

Change image size / batch size / epochs: src/config.py

Augmentations: src/dataset.py (get_transforms)

Backbone model: src/model.py (swap ConvNeXt-Tiny for EfficientNet/ResNet, etc.)

Metrics / plots: src/eval_utils.py

Grad-CAM robustness: src/cam.py auto-picks the last suitable Conv2d (no hard-coded layer names)

🧪 Reproducibility

Seeds are set in the notebook (seed_all(SEED)) and in config.py

Splits (train/val/test) are stratified and persisted as CSV manifests under outputs/metrics/

🧯 Troubleshooting

ModuleNotFoundError: src in the notebook
Add the project root to sys.path or chdir to the repo root at the top of the notebook (the provided notebook includes a helper cell).

Windows build errors for stringzilla / Albumentations
Not used here. If you decide to use Albumentations later, install MSVC Build Tools or remove Albumentations and rely on torchvision transforms.

CUDA/driver issues
Ensure NVIDIA driver supports CUDA 12.x. The PyTorch wheels bundle their own CUDA runtime (e.g., cu124/cu128).