import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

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
            f"sky matches < {match_arcsec}\" = {close_matches}"
        )
