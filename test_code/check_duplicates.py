"""
Leakage check with astropy: same galaxy under different IDs across train/val/test?
Uses the same data preparation and split as new_train_model.py / evaluate_model.py.
Run from the project root:
    .venv/bin/python -u test_code/check_leakage_astropy.py | tee logs/duplicate_check.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "working_code"))

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

from prepare_dataset import prep_dataset
from new_train_model import stratified_split

# ===== Settings: must match the training run =====
N_SAMPLES = None
SEED = 42
USE_COLOUR = True
MATCH_ARCSEC = 2.0


def check_euclid_q1_leakage(train_df, val_df, test_df, match_arcsec=2.0):
    splits = {"train": train_df, "val": val_df, "test": test_df}

    for name, df in splits.items():
        n_id_dups = df["object_id"].duplicated().sum()
        print(f"{name}: {len(df)} rows | internal object_id dups = {n_id_dups}")

    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        df_a, df_b = splits[a], splits[b]

        shared_ids = set(df_a["object_id"]).intersection(df_b["object_id"])

        coords_a = SkyCoord(
            ra=df_a["right_ascension"].to_numpy() * u.deg,
            dec=df_a["declination"].to_numpy() * u.deg,
        )
        coords_b = SkyCoord(
            ra=df_b["right_ascension"].to_numpy() * u.deg,
            dec=df_b["declination"].to_numpy() * u.deg,
        )
        _, sep2d, _ = coords_b.match_to_catalog_sky(coords_a)
        close_matches = int(np.sum(sep2d < match_arcsec * u.arcsec))

        print(
            f"{a} vs {b}: exact object_id overlap = {len(shared_ids)} | "
            f"sky matches < {match_arcsec}\" = {close_matches} "
            f"({close_matches / len(df_b):.4%} of {b})"
        )


if __name__ == "__main__":
    print("Preparing data (same as training)...")
    df = prep_dataset(n_samples=N_SAMPLES, seed=SEED, image_set="colour" if USE_COLOUR else "grey")
    df = df[df["image_exists"]].copy()

    # The catalogue is read as text (dtype=str), so convert the coordinates to numbers
    df["right_ascension"] = df["right_ascension"].astype(float)
    df["declination"] = df["declination"].astype(float)

    train_df, val_df, test_df = stratified_split(df, seed=SEED)
    print(f"Split: train {len(train_df)} | val {len(val_df)} | test {len(test_df)}\n")

    check_euclid_q1_leakage(train_df, val_df, test_df, match_arcsec=MATCH_ARCSEC)
    print("\nDone.")