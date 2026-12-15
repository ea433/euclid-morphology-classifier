import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from prepare_dataset import PROJECT_ROOT
from galaxy_dataset import GalaxyDataset
from galaxy_model import load_model
from new_train_model import CLASS_NAMES

# ===== Settings: must match the misclassification analysis you ran =====
MODEL_PATH = PROJECT_ROOT / "models" / "model_convnext_nall_nocw_augrot90_norel_ls0.1_seed42_colour_lr3e-06_best.pt"   # ← exact name
USE_COLOUR = True
EVAL_SET = "test"
N_EXAMPLES = 8          # galaxies per error type

RESULTS_DIR = PROJECT_ROOT / "logs" / "misclassification" / f"{MODEL_PATH.name}_{EVAL_SET}"
OUT_DIR = RESULTS_DIR / "gradcam"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. The mistakes, from the misclassification analysis
preds = pd.read_csv(RESULTS_DIR / "predictions.csv",
                    dtype={"object_id": str, "tile_index": str})
errors = preds[~preds["correct"]]

# 2. Model + Grad-CAM on the last ConvNeXt stage
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(MODEL_PATH, device=device)
cam = GradCAM(model=model, target_layers=[model.stages[-1]])

def to_rgb(image):
    """Tensor (1 or 3 × 224 × 224) → float RGB image (224 × 224 × 3) for plotting."""
    if USE_COLOUR:
        rgb = image.permute(1, 2, 0).numpy()
    else:
        rgb = np.repeat(image.squeeze(0).numpy()[..., None], 3, axis=2)
    return np.clip(rgb, 0, 1).astype(np.float32)

# 3. One figure per error type
for t in range(len(CLASS_NAMES)):
    for p in range(len(CLASS_NAMES)):
        if t == p:
            continue
        group = (errors[(errors["true"] == t) & (errors["pred"] == p)]
                 .sort_values("confidence", ascending=False)
                 .head(N_EXAMPLES)
                 .reset_index(drop=True))
        if group.empty:
            continue

        dataset = GalaxyDataset(group, colour=USE_COLOUR)
        fig, axes = plt.subplots(len(group), 3, figsize=(9, 3 * len(group)))
        axes = np.atleast_2d(axes)

        for k in range(len(group)):
            row = group.iloc[k]
            image, _ = dataset[k]
            x = image.unsqueeze(0).to(device)
            heat_pred = cam(input_tensor=x, targets=[ClassifierOutputTarget(p)])[0]
            heat_true = cam(input_tensor=x, targets=[ClassifierOutputTarget(t)])[0]
            rgb = to_rgb(image)

            axes[k, 0].imshow(rgb)
            axes[k, 0].set_title(f"{row['object_id']}\nmodel {row['confidence']:.2f} | "
                                 f"Zoobot {row['zoobot_top_fraction']:.2f}", fontsize=8)
            axes[k, 1].imshow(show_cam_on_image(rgb, heat_pred, use_rgb=True))
            axes[k, 1].set_title(f"why '{CLASS_NAMES[p]}' (predicted)", fontsize=8)
            axes[k, 2].imshow(show_cam_on_image(rgb, heat_true, use_rgb=True))
            axes[k, 2].set_title(f"evidence for '{CLASS_NAMES[t]}' (label)", fontsize=8)
            for ax in axes[k]:
                ax.axis("off")

        label = f"true-{CLASS_NAMES[t]}_pred-{CLASS_NAMES[p]}".replace("/", "-")
        fig.suptitle(label, fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{label}_gradcam.png", dpi=110)
        plt.close(fig)
        print(f"Saved {label}_gradcam.png")

# 4. For comparison: correct predictions per class
CORRECT_DIR = RESULTS_DIR / "gradcam_correct"
CORRECT_DIR.mkdir(parents=True, exist_ok=True)

correct = preds[preds["correct"]]

for c in range(len(CLASS_NAMES)):
    group = (correct[correct["true"] == c]
             .sort_values("confidence", ascending=False)
             .head(N_EXAMPLES)
             .reset_index(drop=True))
    if group.empty:
        continue

    dataset = GalaxyDataset(group, colour=USE_COLOUR)
    fig, axes = plt.subplots(len(group), 2, figsize=(6, 3 * len(group)))
    axes = np.atleast_2d(axes)

    for k in range(len(group)):
        row = group.iloc[k]
        image, _ = dataset[k]
        x = image.unsqueeze(0).to(device)
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(c)])[0]
        rgb = to_rgb(image)

        axes[k, 0].imshow(rgb)
        axes[k, 0].set_title(f"{row['object_id']}\nmodel {row['confidence']:.2f} | "
                             f"Zoobot {row['zoobot_top_fraction']:.2f}", fontsize=8)
        axes[k, 1].imshow(show_cam_on_image(rgb, heat, use_rgb=True))
        axes[k, 1].set_title(f"why '{CLASS_NAMES[c]}' (correct)", fontsize=8)
        for ax in axes[k]:
            ax.axis("off")

    label = f"correct-{CLASS_NAMES[c]}".replace("/", "-")
    fig.suptitle(label, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{label}_gradcam.png", dpi=110)
    plt.close(fig)
    print(f"Saved {label}_gradcam.png")
    
print(f"\nAll heatmaps in {OUT_DIR}")