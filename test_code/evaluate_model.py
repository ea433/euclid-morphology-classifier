import sys
import wandb
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix # type: ignore

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(usecwd=True), override=True)

from prepare_dataset import prep_dataset, PROJECT_ROOT
from galaxy_dataset import GalaxyDataset
from galaxy_model import load_model
from new_train_model import stratified_split, CLASS_NAMES

# ===== Settings: must match the training run =====
N_SAMPLES = None
SEED = 42
USE_COLOUR = True # added 10/12

MODEL_PATH = PROJECT_ROOT / "models" / "model_convnext_nall_nocw_augrot90_norel_ls0.1_seed42_colour_lr3e-06_best.pt"
RESULT_PATH = PROJECT_ROOT / "logs" / f"eval_test_{MODEL_PATH.stem}.txt"

# 1. Rebuild the same test set as during training  
df = prep_dataset(n_samples=N_SAMPLES, seed=SEED, image_set="colour" if USE_COLOUR else "grey") # added 10/12
df = df[df["image_exists"]]
_, _, test_df = stratified_split(df, seed=SEED)
print(f"Test set: {len(test_df)} galaxies")

test_loader = DataLoader(GalaxyDataset(test_df, colour=USE_COLOUR), batch_size=64, shuffle=False, num_workers=8)

# 2. Load the saved model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(MODEL_PATH, device=device)

# 3. Predict
all_labels, all_preds = [], []
with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.tolist())

# 4. Results
accuracy = accuracy_score(all_labels, all_preds)
macro_f1 = f1_score(all_labels, all_preds, average="macro")
baseline = max(all_labels.count(c) for c in range(len(CLASS_NAMES))) / len(all_labels)

text = (
    f"Model: {MODEL_PATH.name}\n"
    f"Test galaxies: {len(all_labels)}\n\n"
    f"Accuracy: {accuracy:.3f}\n"
    f"Macro F1: {macro_f1:.3f}\n"
    f"Majority baseline: {baseline:.3f}\n\n"
    f"{classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=3)}\n"
    f"Confusion matrix (rows = true, columns = predicted):\n"
    f"{confusion_matrix(all_labels, all_preds)}\n"
)
print(text)

RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
RESULT_PATH.write_text(text)
print(f"Saved to {RESULT_PATH}")

wandb.init(
    project="euclid-morphology-classifier",
    name=f"eval_{MODEL_PATH.name}",
    job_type="evaluation",
    config={"model_file": MODEL_PATH.name, "eval_set": "test", "n_samples": N_SAMPLES, "seed": SEED, "colour": USE_COLOUR},
)
per_class= f1_score(all_labels, all_preds, average=None, labels=[0, 1, 2])
wandb.log({
    "test_accuracy": accuracy,
    "test_macro_f1": macro_f1,
    "test_majority_baseline": baseline,
    "test_smooth_f1": per_class[0],
    "test_featured_f1": per_class[1],
    "test_problem_f1": per_class[2],
    "test_confusion_matrix": wandb.plot.confusion_matrix(
        y_true=all_labels, preds=all_preds, class_names=CLASS_NAMES),
})
wandb.finish()