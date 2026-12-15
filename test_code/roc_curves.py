import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score

from prepare_dataset import PROJECT_ROOT
from new_train_model import CLASS_NAMES

RESULTS_DIR = PROJECT_ROOT / "logs" / "misclassification" / "model_convnext_nall_nocw_augrot90_norel_ls0.1_seed42_colour_lr3e-06_best.pt_test"   # ← from ls
preds = pd.read_csv(RESULTS_DIR / "predictions.csv")

fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

for c, name in enumerate(CLASS_NAMES):
    is_class = (preds["true"] == c)              # 1 = this class, 0 = the rest
    scores = preds[f"prob_{name}"]               # the model's probability for this class

    fpr, tpr, _ = roc_curve(is_class, scores)
    auc = roc_auc_score(is_class, scores)
    ax_roc.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")

    precision, recall, _ = precision_recall_curve(is_class, scores)
    ap = average_precision_score(is_class, scores)
    ax_pr.plot(recall, precision, label=f"{name} (AP {ap:.3f})")

    print(f"{name}: ROC AUC {auc:.3f} | average precision {ap:.3f}")

ax_roc.plot([0, 1], [0, 1], "k--", label="random guessing")
ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (one vs rest)")
ax_roc.legend()
ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves")
ax_pr.legend()

fig.tight_layout()
fig.savefig(RESULTS_DIR / "roc_pr_curves.png", dpi=120)
print(f"Saved {RESULTS_DIR / 'roc_pr_curves.png'}")