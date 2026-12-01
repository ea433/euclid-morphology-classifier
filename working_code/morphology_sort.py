from pathlib import Path
import shutil
from prepare_dataset import prep_dataset, PROJECT_ROOT

CLASS_NAMES = ["smooth", "featured_disk", "problem"]
OUTPUT_DIR = PROJECT_ROOT / "data" / "by_class"

LABEL_COLUMNS = [
    "smooth-or-featured_smooth_fraction",
    "smooth-or-featured_featured-or-disk_fraction",
    "smooth-or-featured_problem_fraction",
]


def organise_by_class():
    # 1. All galaxies in the catalogue, with their image paths
    df = prep_dataset(n_samples=None)
    df = df[df["image_exists"]]

    # 2. Label per galaxy: the class with the highest fraction
    df["label"] = df[LABEL_COLUMNS].to_numpy().argmax(axis=1)

    # 3. One folder per class, with the matching images in it
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        class_df = df[df["label"] == label]
        for image_path in class_df["image_path"]:
            shutil.copy2(image_path, class_dir / Path(image_path).name)

        print(f"{class_name}: {len(class_df)} images")


if __name__ == "__main__":
    organise_by_class()