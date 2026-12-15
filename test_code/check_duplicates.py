"""
Leakage check with astropy: same galaxy under different IDs across train/val/test?
Uses the same data preparation and split as new_train_model.py / evaluate_model.py.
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
from prepare_dataset import CSV_PATH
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

    
    raw = pd.read_csv(CSV_PATH, dtype=str)
    raw.columns = raw.columns.str.strip()
    print("Raw catalogue columns:", raw.columns.tolist())

    ra_col = next(c for c in raw.columns if c.lower() in ("ra", "right_ascension", "ra_deg", "ra_icrs"))
    dec_col = next(c for c in raw.columns if c.lower() in ("dec", "declination", "dec_deg", "dec_icrs"))
    print(f"Using coordinates columns: {ra_col}, {dec_col}")

    for col in ("object_id", "tile_index"):
        raw[col] = raw[col].str.strip()
    coords = raw[["object_id", "tile_index", ra_col, dec_col]].rename(
        columns={ra_col: "right_ascension", dec_col: "declination"})

    before = len(df)
    df = df.merge(coords, on=["object_id", "tile_index"], how="left")
    assert len(df) == before, "merge changed the number of rows"
    print(f"Galaxies without coordinates: {df['right_ascension'].isna().sum()}")

    df["right_ascension"] = df["right_ascension"].astype(float)
    df["declination"] = df["declination"].astype(float)

    

    train_df, val_df, test_df = stratified_split(df, seed=SEED)
    print(f"Split: train {len(train_df)} | val {len(val_df)} | test {len(test_df)}\n")

    check_euclid_q1_leakage(train_df, val_df, test_df, match_arcsec=MATCH_ARCSEC)
    print("\nDone.")

    ['object_id', 'tile_index', 'smooth-or-featured_smooth_fraction', 'smooth-or-featured_featured-or-disk_fraction', 'smooth-or-featured_problem_fraction', 'image_path', 'image_exists', 'label']


"""
Generated Output:

Preparing data (same as training)...
Sampled 380111 galaxies, 0 without an image
Raw catalogue columns: ['object_id', 'right_ascension', 'declination', 'segmentation_area', 'flux_segmentation', 'flux_detection_total', 'flux_vis_1fwhm_aper', 'mumax_minus_mag', 'mu_max', 'ellipticity', 'kron_radius', 'segmentation_map_id', 'tile_index', 'mag_segmentation', 'ra', 'dec', 'release_name', 'vis_loc', 'nir_y_loc', 'jpg_loc_generic', 'id_str', 'smooth-or-featured_smooth_fraction', 'smooth-or-featured_featured-or-disk_fraction', 'smooth-or-featured_problem_fraction', 'disk-edge-on_yes_fraction', 'disk-edge-on_no_fraction', 'has-spiral-arms_yes_fraction', 'has-spiral-arms_no_fraction', 'bar_strong_fraction', 'bar_weak_fraction', 'bar_no_fraction', 'bulge-size_dominant_fraction', 'bulge-size_large_fraction', 'bulge-size_moderate_fraction', 'bulge-size_small_fraction', 'bulge-size_none_fraction', 'how-rounded_round_fraction', 'how-rounded_in-between_fraction', 'how-rounded_cigar-shaped_fraction', 'edge-on-bulge_boxy_fraction', 'edge-on-bulge_none_fraction', 'edge-on-bulge_rounded_fraction', 'spiral-winding_tight_fraction', 'spiral-winding_medium_fraction', 'spiral-winding_loose_fraction', 'spiral-arm-count_1_fraction', 'spiral-arm-count_2_fraction', 'spiral-arm-count_3_fraction', 'spiral-arm-count_4_fraction', 'spiral-arm-count_more-than-4_fraction', 'spiral-arm-count_cant-tell_fraction', 'merging_none_fraction', 'merging_minor-disturbance_fraction', 'merging_major-disturbance_fraction', 'merging_merger_fraction', 'clumps_yes_fraction', 'clumps_no_fraction', 'problem_star_fraction', 'problem_artifact_fraction', 'problem_zoom_fraction', 'artifact_satellite_fraction', 'artifact_scattered_fraction', 'artifact_diffraction_fraction', 'artifact_ray_fraction', 'artifact_saturation_fraction', 'artifact_other_fraction', 'artifact_ghost_fraction', 'log_segmentation_area', 'log_kron_radius', 'cutout_width_arcsec', 'warning_galaxy_fails_training_cuts', 'jpg_loc_gz_arcsinh_vis_y', 'jpg_loc_gz_arcsinh_vis_only', 'jpg_loc_gz_arcsinh_vis_lsb']
Using coordinates columns: right_ascension, declination
Galaxies without coordinates: 0
Split: train 266077 | val 57017 | test 57017

train: 266077 rows | internal object_id dups = 0
val: 57017 rows | internal object_id dups = 0
test: 57017 rows | internal object_id dups = 0
train vs val: exact object_id overlap = 0 | sky matches < 2.0" = 106 (0.1859% of val)
train vs test: exact object_id overlap = 0 | sky matches < 2.0" = 127 (0.2227% of test)
val vs test: exact object_id overlap = 0 | sky matches < 2.0" = 15 (0.0263% of test)

Done.
"""
