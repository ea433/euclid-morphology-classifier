import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import torch
from torchvision.utils import save_image
from prepare_dataset import prep_dataset, PROJECT_ROOT
from galaxy_dataset import GalaxyDataset

df = prep_dataset(n_samples=10, seed=42)
df = df[df["image_exists"]]

train_dataset = GalaxyDataset(df, augment=True, rotation="rot90")
val_dataset = GalaxyDataset(df)

#1 same galaxy fetched 8x with augmentation
augmented = [train_dataset[0][0] for _ in range(8)]

#2 same galaxy fetched 2x without augmentation
plain_1 = val_dataset[0][0]
plain_2 = val_dataset[0][0]

print("Augmented versions all different:", not all(torch.equal(augmented[0], a) for a in augmented[1:]))
print("Validation versions identical:", torch.equal(plain_1, plain_2))
print("Label stays the same:", train_dataset[0][1] == val_dataset[0][1])

#save as one image
out_path = PROJECT_ROOT / "logs" / "fr4_augmentation_example.png"
out_path.parent.mkdir(exist_ok=True)
save_image([plain_1] + augmented, out_path, nrow=3)
print(f"Saved example to {out_path}")

print(train_dataset.transform)

