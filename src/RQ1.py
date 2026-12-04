import pandas as pd
from typing import Dict, Tuple, List
import numpy as np
from scipy import stats

from src.constants import (
    WEIMS_COLUMNS,
    JOB_ENJOYMENT_COL,
    GENDER_COL,
    BIRTHYEAR_COL,
    CURRENT_LOC_COL,
)


def demographics_summary(df: pd.DataFrame) -> Dict[str, pd.Series]:
    """
    Optional helper: reproduce the headline distributions (gender, current location, birth year bins).
    """
    out = {}

    if GENDER_COL in df.columns:
        out["gender_pct"] = (
            df[GENDER_COL].value_counts(dropna=False, normalize=True) * 100
        ).round(2)

    if CURRENT_LOC_COL in df.columns:
        out["current_location_pct"] = (
            df[CURRENT_LOC_COL].value_counts(dropna=False, normalize=True) * 100
        ).round(2)

    if BIRTHYEAR_COL in df.columns:
        years = pd.to_numeric(df[BIRTHYEAR_COL], errors="coerce")
        # Bins matching the figure ranges shown in the paper
        bins = [1973, 1980, 1988, 1996, 2004, 2012]
        labels = ["1973-1980", "1981-1988", "1989-1996", "1997-2004", "2005-2012"]
        binned = pd.cut(years, bins=bins, labels=labels, include_lowest=True)
        out["birthyear_bins_pct"] = (
            (binned.value_counts(dropna=False, normalize=True) * 100)
            .reindex(labels)
            .round(2)
        )

    return out


def descriptive_stats(series: pd.Series) -> Dict[str, float]:
    """
    Replicates the descriptive stats you report:
    Mean, Normalized Mean, SD, Median, Mode, Variance, Skewness, Kurtosis.
    """
    x = series.dropna().astype(float)
    if len(x) == 0:
        return {
            k: np.nan
            for k in ["mean", "nm", "sd", "median", "mode", "var", "skew", "kurt"]
        }

    mean = float(x.mean())
    nm = float((mean - 1.0) / 6.0)  # normalization consistent with paper's NM values
    sd = float(x.std(ddof=1))
    median = float(x.median())

    # Mode: handle multi-modal distributions by taking the smallest mode (stable choice)
    mode_vals = x.mode(dropna=True)
    mode = float(mode_vals.min()) if len(mode_vals) else np.nan

    var = float(x.var(ddof=1))
    skew = float(stats.skew(x, bias=False))
    kurt = float(stats.kurtosis(x, fisher=True, bias=False))
    return {
        "mean": mean,
        "nm": nm,
        "sd": sd,
        "median": median,
        "mode": mode,
        "var": var,
        "skew": skew,
        "kurt": kurt,
        "n": int(len(x)),
    }


def build_tables(df_sub: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
    - Table I equivalent: mean, normalized mean, sd, median, mode
    - Table II equivalent: variance, skewness, kurtosis
    """
    rows = []
    for sub in ["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO"]:
        d = descriptive_stats(df_sub[sub])
        rows.append(
            {
                "Subscale": sub,
                "Mean (M)": d["mean"],
                "Normalized Mean (NM)": d["nm"],
                "SD": d["sd"],
                "Median": d["median"],
                "Mode": d["mode"],
                "Variance": d["var"],
                "Skewness": d["skew"],
                "Kurtosis": d["kurt"],
                "N": d["n"],
            }
        )

    full = pd.DataFrame(rows).set_index("Subscale")

    table_I = full[
        ["Mean (M)", "Normalized Mean (NM)", "SD", "Median", "Mode", "N"]
    ].copy()
    table_II = full[["Variance", "Skewness", "Kurtosis", "N"]].copy()
    return table_I, table_II
