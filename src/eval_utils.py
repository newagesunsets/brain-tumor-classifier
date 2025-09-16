import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay
import torch
from torch.utils.data import DataLoader
from .config import CLASS_TO_IDX
from pathlib import Path

IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    ys, ps, logits_all, paths = [], [], [], []
    for xb, yb, fpaths in loader:
        xb = xb.to(device)
        logits = model(xb)
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        ys.extend(yb.numpy().tolist())
        ps.extend(prob.argmax(axis=1).tolist())
        logits_all.append(prob)
        paths.extend(list(fpaths))
    probs = np.concatenate(logits_all, axis=0)
    return np.array(ys), np.array(ps), probs, paths

def plot_confusion(y_true, y_pred, classes, save_path=None):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(6,5))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title("Confusion Matrix")
    ax.figure.colorbar(im, ax=ax)
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center", color="white" if cm[i, j] > cm.max()/2. else "black")
    fig.tight_layout()
    if save_path: fig.savefig(save_path, dpi=160, bbox_inches="tight")
    return fig

def per_class_report(y_true, y_pred, classes, save_path=None):
    rep = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)
    # Save a simple text version
    if save_path:
        import json, pathlib
        pathlib.Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(rep, f, indent=2)
    return rep

def plot_roc_pr(y_true, probs, classes, save_prefix=None):
    # One-vs-rest ROC/PR
    y_bin = np.eye(len(classes))[y_true]
    fig_roc, fig_pr = plt.figure(figsize=(6,5)), plt.figure(figsize=(6,5))
    axr = fig_roc.add_subplot(111); axp = fig_pr.add_subplot(111)
    for i, c in enumerate(classes):
        RocCurveDisplay.from_predictions(y_bin[:, i], probs[:, i], name=c, ax=axr)
        PrecisionRecallDisplay.from_predictions(y_bin[:, i], probs[:, i], name=c, ax=axp)
    axr.set_title("One-vs-Rest ROC"); axp.set_title("One-vs-Rest Precision-Recall")
    fig_roc.tight_layout(); fig_pr.tight_layout()
    if save_prefix:
        fig_roc.savefig(f"{save_prefix}_roc.png", dpi=160, bbox_inches="tight")
        fig_pr.savefig(f"{save_prefix}_pr.png", dpi=160, bbox_inches="tight")
    return fig_roc, fig_pr
