import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

from working_code.prepare_dataset import prep_dataset
from working_code.new_train_model import stratified_split, report_class_balance

df = prep_dataset(n_samples=10000, seed=42)
df = df[df["image_exists"]]

train_df, val_df, test_df = stratified_split(df, seed=42)

print(f"Training: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
report_class_balance(df, {"Train": train_df, "Validation": val_df, "Test": test_df})

# no galaxy may appear in two parts: e.g. in training and validation
overlap = (set(train_df["object_id"]) & set(val_df["object_id"])) | \
          (set(train_df["object_id"]) & set(test_df["object_id"])) | \
          (set(val_df["object_id"]) & set(test_df["object_id"]))
print(f"Overlap between subsets: {len(overlap)}")

'''
OUTPUT:
    Sampled 10000 galaxies, 0 without an image
    Training: 7000, Validation: 1500, Test: 1500
    Full dataset: Smooth 55.8%, Featured/Disk 38.8%, Problem 5.4%
    Train (7000): Smooth 55.8%, Featured/Disk 38.8%, Problem 5.4% | max difference 0.00 pp ACCEPTABLE
    Validation (1500): Smooth 55.8%, Featured/Disk 38.8%, Problem 5.4% | max difference 0.04 pp ACCEPTABLE
    Test (1500): Smooth 55.9%, Featured/Disk 38.8%, Problem 5.3% | max difference 0.04 pp ACCEPTABLE
    Overlap between subsets: 0
'''