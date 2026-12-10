from pathlib import Path
import pandas as pd

PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
DATA_DIR = PROJECT_ROOT / "data" 

CSV_PATH = DATA_DIR / "morphology_catalogue.csv"
#IMAGE_ROOT = DATA_DIR / "cutouts_jpg_gz_arcsinh_vis_only.tar" 

IMAGE_SETS = {
    "grey":   (DATA_DIR / "images_grayscale", "vis_only"),
    "colour": (DATA_DIR / "images_vis_y",     "vis_y"),
}

label_columns = [
    "smooth-or-featured_smooth_fraction",
    "smooth-or-featured_featured-or-disk_fraction",
    "smooth-or-featured_problem_fraction",
]
NEEDED_COLUMNS = ["object_id", "tile_index"] + label_columns

def prep_dataset(n_samples=10000, seed=42, image_set="grey"): # default (42) is only used when no seed is given, set seed in new_train_model.py to change it between runs
    image_root, suffix = IMAGE_SETS[image_set]
    # 1. Load the full catalogue (only the needed columns)
    
    def is_needed(column_name):
        return column_name.strip() in NEEDED_COLUMNS

    df = pd.read_csv(CSV_PATH, usecols=is_needed, dtype="str")
    df.columns = df.columns.str.strip()   # remove spaces around column names

    df["object_id"] = df["object_id"].str.strip()
    df["tile_index"] = df["tile_index"].str.strip()
    df[label_columns] = df[label_columns].astype(float)  # convert fractions to float

    # 2. Random sample with a fixed seed (FR1)
    if n_samples is None or n_samples >= len(df): # all samples or more than available
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # take all galaxies, frac=1 means 100% of rows
    else:
        df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True) # take an n sample of rows 

    def get_image_path(row):
        tile = (row["tile_index"])
        object_id = (row["object_id"]).replace("-", "NEG")

        filename = f"{tile}_{object_id}_gz_arcsinh_{suffix}.jpg"
        return image_root / tile / filename

    # Check which images exist, and report how many are missing
    df["image_path"] = df.apply(get_image_path, axis=1)
    df["image_exists"] = df["image_path"].apply(lambda path: path.exists())
    missing = (~df["image_exists"]).sum()
    print(f"Sampled {len(df)} galaxies, {missing} without an image")

    df["label"] = df[label_columns].to_numpy().argmax(axis=1)
    return df