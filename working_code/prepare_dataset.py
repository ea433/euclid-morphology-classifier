from pathlib import Path
import pandas as pd

PROJECT_ROOT = (Path(__file__).resolve().parent.parent)
DATA_DIR = PROJECT_ROOT / "data" 

CSV_PATH = DATA_DIR / "morphology_catalogue.csv"
#IMAGE_ROOT = DATA_DIR / "cutouts_jpg_gz_arcsinh_vis_only.tar" 
IMAGE_ROOT = DATA_DIR / "images"

NEEDED_COLUMNS = [
    "object_id",
    "tile_index",
    "smooth-or-featured_smooth_fraction",
    "smooth-or-featured_featured-or-disk_fraction",
    "smooth-or-featured_problem_fraction",
]

def prep_dataset(n_samples=10000, seed=42):
    # 1. Load the full catalogue (only the needed columns)
    def is_needed(column_name):
        return column_name.strip() in NEEDED_COLUMNS

    df = pd.read_csv(CSV_PATH, usecols=is_needed)
    df.columns = df.columns.str.strip()   # remove spaces around column names

    # 2. Random sample with a fixed seed (FR1)
    df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)

    def get_image_path(row):
        tile = str(row["tile_index"])
        object_id = str(row["object_id"]).replace("-", "NEG")

        filename = (
            f"{tile}_{object_id}_gz_arcsinh_vis_only.jpg"
        )

        return IMAGE_ROOT / tile / filename

    # Check which images exist, and report how many are missing
    df["image_exists"] = df["image_path"].apply(lambda path: path.exists())
    missing = (~df["image_exists"]).sum()
    print(f"Sampled {n_samples} galaxies, {missing} without an image")

    return df

