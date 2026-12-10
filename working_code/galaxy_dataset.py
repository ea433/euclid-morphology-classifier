import random
import torchvision.transforms.functional as F

from PIL import Image
from torchvision import transforms
from prepare_dataset import prep_dataset
from torch.utils.data import Dataset, DataLoader

class RandomRotate90:
    def __call__(self, img):
        return F.rotate(img, random.choice([0, 90, 180, 270]))

def get_transform(augment=False, rotation="free"):
    steps = [transforms.Resize((224, 224))]
    if augment: # FR4 only for training images
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()]
        if rotation == "rot90":
            steps.append(RandomRotate90())
        else:
            steps.append(transforms.RandomRotation(degrees=180, interpolation=transforms.InterpolationMode.BILINEAR))
    steps.append(transforms.ToTensor())
    return transforms.Compose(steps)

def process_image(image_path, transform, colour=False):
    with Image.open(image_path) as img:
        img = img.convert("RGB" if colour else "L")
        image_tensor = transform(img)

    return image_tensor


# Step 2: Create a PyTorch Dataset
class GalaxyDataset(Dataset):
    def __init__(self, dataframe, augment=False, rotation="free", colour=False):
        self.df = dataframe.reset_index(drop=True)
        self.transform = get_transform(augment, rotation)
        self.colour = colour

        self.label_columns = [
            "smooth-or-featured_smooth_fraction",
            "smooth-or-featured_featured-or-disk_fraction",
            "smooth-or-featured_problem_fraction"
        ]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        image = process_image(row["image_path"], self.transform, self.colour)

        fractions = row[self.label_columns]
        label = int(fractions.to_numpy().argmax())

        return image, label


if __name__ == "__main__":
    df = prep_dataset()

    # Select only galaxies with existing images
    valid_images = df[df["image_exists"]]

    label_columns = [
        "smooth-or-featured_smooth_fraction",
        "smooth-or-featured_featured-or-disk_fraction",
        "smooth-or-featured_problem_fraction"
    ]

    print(valid_images[label_columns].head(10))

    print("\nMissing values:")
    print(valid_images[label_columns].isna().sum())

    # Retrieve the path of the first valid image
    first_path = valid_images["image_path"].iloc[0]

    # Pass that path to our function
    image_tensor = process_image(first_path, get_transform())

    print(image_tensor.shape)
    print(image_tensor.dtype)

    # Step 3: Create the Dataset and DataLoader
    dataset = GalaxyDataset(valid_images)

    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    # Retrieve the first batch
    images, labels = next(iter(dataloader))

    print("\nNumber of galaxies:", len(dataset))
    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)
    print("First 10 labels:", labels[:10])
