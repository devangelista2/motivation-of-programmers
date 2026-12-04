import pandas as pd
from dataclasses import dataclass

from src.constants import (
    WEIMS_COLUMNS,
    JOB_ENJOYMENT_COL,
    GENDER_COL,
    BIRTHYEAR_COL,
    CURRENT_LOC_COL,
)


@dataclass
class CleaningConfig:
    """
    Controls which rows are kept for which analyses.
    """

    require_complete_weims: bool = True
    require_job_enjoyment_for_corr: bool = True


def _coerce_numeric(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)

    # Coerce WEIMS items + job enjoyment to numeric where possible
    weims_item_cols = [c for sub in WEIMS_COLUMNS.values() for c in sub]
    df = _coerce_numeric(df, weims_item_cols + [JOB_ENJOYMENT_COL])

    return df


def assert_required_columns(df: pd.DataFrame) -> None:
    missing = []
    for subscale, cols in WEIMS_COLUMNS.items():
        for c in cols:
            if c not in df.columns:
                missing.append((subscale, c))
    if JOB_ENJOYMENT_COL not in df.columns:
        missing.append(("META", JOB_ENJOYMENT_COL))

    if missing:
        msg_lines = ["Missing required columns (check your Excel headers):"]
        msg_lines += [f"- [{sub}] {col}" for sub, col in missing]
        raise KeyError("\n".join(msg_lines))


def compute_subscales(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds participant-level subscale scores as mean of the 3 items per subscale.
    """
    out = df.copy()
    for subscale, cols in WEIMS_COLUMNS.items():
        out[subscale] = out[cols].mean(
            axis=1, skipna=False
        )  # strict mean if any missing -> NaN
    return out


def filter_complete_weims(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows with complete WEIMS subscales (i.e., all 18 items present).
    """
    weims_item_cols = [c for sub in WEIMS_COLUMNS.values() for c in sub]
    return df.dropna(subset=weims_item_cols).copy()
