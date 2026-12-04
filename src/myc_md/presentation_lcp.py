"""Read cached LCP profiles and standardise presentation table columns.

The numerical summary and column handling are unchanged from the staged 2.0
presentation notebook. This module does not recalculate LCP from trajectories.
"""

import numpy as np
import pandas as pd


def load_lcp_profile(sid, separation, resolve_cached_file, bundles):
    path = resolve_cached_file(sid, f"cache/lcp_ca_separation_{separation}.npz")
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as data:
        distances = np.asarray(data["distances"], dtype=float)
    start = bundles[sid]["start"]
    positions = np.arange(start, start + distances.shape[2], dtype=int)
    flattened = distances.reshape(-1, distances.shape[2])
    return pd.DataFrame({
        "Residue position": positions,
        "Median LCP distance (Å)": np.nanmedian(flattened, axis=0),
        "Q1 LCP distance (Å)": np.nanquantile(flattened, .25, axis=0),
        "Q3 LCP distance (Å)": np.nanquantile(flattened, .75, axis=0),
    })

# Shared helper lifted from source cell 12

def standardise_lcp_columns(df, dataframe_name="LCP dataframe"):
    """
    Standardise the column names returned by the LCP cache loader.

    Final required names:
        Residue position
        Median LCP distance (Å)
        Q1 LCP distance (Å)
        Q3 LCP distance (Å)
    """

    if df is None:
        return None

    df = df.copy()

    print(f"\n{dataframe_name}")
    print("Original columns:", list(df.columns))

    # --------------------------------------------------------
    # Normalised text representation of each column name
    # --------------------------------------------------------

    def normalise(text):
        return (
            str(text)
            .lower()
            .replace("α", "alpha")
            .replace("–", "-")
            .replace("—", "-")
            .replace("å", "a")
            .strip()
        )

    normalised_columns = {
        column: normalise(column)
        for column in df.columns
    }

    # --------------------------------------------------------
    # POSITION COLUMN
    # --------------------------------------------------------

    position_col = None

    preferred_position_names = [
        "Residue position",
        "MYC residue position",
        "Start residue",
        "Start residue position",
        "Starting residue",
        "Position",
    ]

    for candidate in preferred_position_names:
        if candidate in df.columns:
            position_col = candidate
            break

    if position_col is None:
        for column, text in normalised_columns.items():
            if (
                "residue" in text
                and (
                    "position" in text
                    or "start" in text
                )
            ):
                position_col = column
                break

    # --------------------------------------------------------
    # MEDIAN COLUMN
    # --------------------------------------------------------

    median_col = None

    preferred_median_names = [
        "Median LCP distance (Å)",
        "Median distance (Å)",
        "Median LCP distance",
        "Median distance",
        "Median",
    ]

    for candidate in preferred_median_names:
        if candidate in df.columns:
            median_col = candidate
            break

    if median_col is None:
        for column, text in normalised_columns.items():
            if "median" in text:
                median_col = column
                break

    # --------------------------------------------------------
    # Q1 COLUMN
    # --------------------------------------------------------

    q1_col = None

    preferred_q1_names = [
        "Q1 LCP distance (Å)",
        "Q1 distance (Å)",
        "Q1 LCP distance",
        "Q1 distance",
        "Q1",
        "25th percentile",
        "25% percentile",
        "Lower quartile",
    ]

    for candidate in preferred_q1_names:
        if candidate in df.columns:
            q1_col = candidate
            break

    if q1_col is None:
        for column, text in normalised_columns.items():

            if (
                "q1" in text
                or "25th" in text
                or "25%" in text
                or "lower quartile" in text
            ):
                q1_col = column
                break

    # --------------------------------------------------------
    # Q3 COLUMN
    # --------------------------------------------------------

    q3_col = None

    preferred_q3_names = [
        "Q3 LCP distance (Å)",
        "Q3 distance (Å)",
        "Q3 LCP distance",
        "Q3 distance",
        "Q3",
        "75th percentile",
        "75% percentile",
        "Upper quartile",
    ]

    for candidate in preferred_q3_names:
        if candidate in df.columns:
            q3_col = candidate
            break

    if q3_col is None:
        for column, text in normalised_columns.items():

            if (
                "q3" in text
                or "75th" in text
                or "75%" in text
                or "upper quartile" in text
            ):
                q3_col = column
                break

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    missing = []

    if position_col is None:
        missing.append("residue/start position")

    if median_col is None:
        missing.append("median LCP distance")

    if q1_col is None:
        missing.append("Q1 / 25th percentile")

    if q3_col is None:
        missing.append("Q3 / 75th percentile")

    if missing:
        raise KeyError(
            f"{dataframe_name}: could not identify {missing}.\n"
            f"Available columns: {list(df.columns)}"
        )

    # --------------------------------------------------------
    # RENAME
    # --------------------------------------------------------

    rename_dict = {}

    if position_col != "Residue position":
        rename_dict[position_col] = "Residue position"

    if median_col != "Median LCP distance (Å)":
        rename_dict[median_col] = "Median LCP distance (Å)"

    if q1_col != "Q1 LCP distance (Å)":
        rename_dict[q1_col] = "Q1 LCP distance (Å)"

    if q3_col != "Q3 LCP distance (Å)":
        rename_dict[q3_col] = "Q3 LCP distance (Å)"

    df = df.rename(columns=rename_dict)

    # --------------------------------------------------------
    # FORCE NUMERIC
    # --------------------------------------------------------

    for column in [
        "Residue position",
        "Median LCP distance (Å)",
        "Q1 LCP distance (Å)",
        "Q3 LCP distance (Å)",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = (
        df
        .dropna(subset=["Residue position"])
        .sort_values("Residue position")
        .reset_index(drop=True)
    )

    print(
        "Standardised columns:",
        [
            "Residue position",
            "Median LCP distance (Å)",
            "Q1 LCP distance (Å)",
            "Q3 LCP distance (Å)",
        ]
    )

    return df
