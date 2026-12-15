from curses.ascii import US
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

from prepare_dataset import prep_dataset, PROJECT_ROOT, label_columns
from galaxy_dataset import GalaxyDataset
from galaxy_model import load_model
from new_train_model import stratified_split, CLASS_NAMES

MODEL_PATH = PROJECT_ROOT / "models" / "model_convnext_nall_nocw_augrot90_norel_ls0.1_seed42_colour_lr3e-06_best.pt"   # later: your final model
EVAL_SET = "val"          # later, for the final analysis: "test"
N_SAMPLES = None          # must match how the model was trained
SPLIT_SEED = 42           # must match the training split
N_EXAMPLES = 16           # images per error type in the grids
USE_COLOUR = True

OUT_DIR = PROJECT_ROOT / "logs" / "misclassification" / f"{MODEL_PATH.name}_{EVAL_SET}"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. The same split as in training
df = prep_dataset(n_samples=N_SAMPLES, seed=SPLIT_SEED, image_set="colour" if USE_COLOUR else "grey")
df = df[df["image_exists"]]
_, val_df, test_df = stratified_split(df, seed=SPLIT_SEED)
eval_df = (val_df if EVAL_SET == "val" else test_df).reset_index(drop=True)
print(f"Evaluating {len(eval_df)} galaxies ({EVAL_SET})")

dataset = GalaxyDataset(eval_df, colour=USE_COLOUR)                       # no augmentation
loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=8)

# 2. Predict, keeping the probabilities
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(MODEL_PATH, device=device)

all_probs = []
with torch.no_grad():
    for images, _ in loader:
        all_probs.append(torch.softmax(model(images.to(device)), dim=1).cpu())
probs = torch.cat(all_probs).numpy()

# 3. One row per galaxy
eval_df["true"] = eval_df["label"]
eval_df["pred"] = probs.argmax(axis=1)
for i, name in enumerate(CLASS_NAMES):
    eval_df[f"prob_{name}"] = probs[:, i]
eval_df["confidence"] = probs.max(axis=1)
eval_df["correct"] = eval_df["true"] == eval_df["pred"]
eval_df["zoobot_top_fraction"] = eval_df[label_columns].max(axis=1)

eval_df.to_csv(OUT_DIR / "predictions.csv", index=False)

# 4. Summary
errors = eval_df[~eval_df["correct"]]
print(f"\nAccuracy: {eval_df['correct'].mean():.3f} | errors: {len(errors)}")

names = dict(enumerate(CLASS_NAMES))
print("\nConfusion (rows = true, columns = predicted):")
print(pd.crosstab(eval_df["true"].map(names), eval_df["pred"].map(names)))

print("\nMost common error types:")
print(errors.groupby([errors["true"].map(names), errors["pred"].map(names)]).size()
            .sort_values(ascending=False))

print("\nAverage model confidence:")
print(f"  correct: {eval_df.loc[eval_df['correct'], 'confidence'].mean():.3f}")
print(f"  wrong:   {errors['confidence'].mean():.3f}")

print("\nError rate by how sure Zoobot was (top fraction):")
bins = pd.cut(eval_df["zoobot_top_fraction"], [0, 0.5, 0.6, 0.8, 1.0])
print((1 - eval_df.groupby(bins, observed=True)["correct"].mean()).round(3))

if "in_extrapolated_selection" in eval_df.columns:
    print("\nError rate, extrapolated vs not:")
    print((1 - eval_df.groupby("in_extrapolated_selection")["correct"].mean()).round(3))

print(f"Errors with confidence > 0.9: {(errors['confidence'] > 0.9).mean():.1%}")

# 5. Image grids of the most confident mistakes per error type
for t in range(len(CLASS_NAMES)):
    for p in range(len(CLASS_NAMES)):
        if t == p:
            continue
        group = eval_df[(eval_df["true"] == t) & (eval_df["pred"] == p)]
        if group.empty:
            continue
        worst = group.sort_values("confidence", ascending=False).head(N_EXAMPLES)
        label = f"true-{CLASS_NAMES[t]}_pred-{CLASS_NAMES[p]}".replace("/", "-")

        fig, axes = plt.subplots(4, 4, figsize=(12, 13))
        for ax, (i, row) in zip(axes.flat, worst.iterrows()):
            image = dataset[i][0]
            if USE_COLOUR:
                ax.imshow(image.permute(1, 2, 0).numpy())  # Cx224x224 -> 224x224xC
            else:
                ax.imshow(image.squeeze(0).numpy(), cmap="gray")  # 1x224x224 -> 224x224
            ax.set_title(
                f"{row['object_id']}\n"
                f"Model {row['confidence']:.2f} | Zoobot {row['zoobot_top_fraction']:.2f}",
                fontsize=8
            )
            ax.axis("off")
        for ax in axes.flat[len(worst):]:
            ax.axis("off")
        fig.suptitle(label, fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"{label}.png", dpi=120)
        plt.close(fig)

        worst[["object_id", "tile_index", "confidence", "zoobot_top_fraction"] + label_columns] \
            .to_csv(OUT_DIR / f"{label}.csv", index=False)

print(f"\nSaved everything to {OUT_DIR}")