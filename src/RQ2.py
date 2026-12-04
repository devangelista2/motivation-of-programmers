import pandas as pd
from typing import Dict


def compute_indices_from_means(table_I: pd.DataFrame) -> Dict[str, float]:
    """
    Computes W-SDI, W-SDM, W-NSDM using the subscale MEANS,
    matching how they are presented in the paper.
    """
    IM = float(table_I.loc["IM", "Mean (M)"])
    INTEG = float(table_I.loc["INTEG", "Mean (M)"])
    IDEN = float(table_I.loc["IDEN", "Mean (M)"])
    INTRO = float(table_I.loc["INTRO", "Mean (M)"])
    EXT = float(table_I.loc["EXT", "Mean (M)"])
    AMO = float(table_I.loc["AMO", "Mean (M)"])

    w_sdi = (3 * IM) + (2 * INTEG) + (1 * IDEN) + (-1 * INTRO) + (-2 * EXT) + (-3 * AMO)
    w_sdm = IM + INTEG + IDEN
    w_nsdm = INTRO + EXT + AMO
    return {"W-SDI": float(w_sdi), "W-SDM": float(w_sdm), "W-NSDM": float(w_nsdm)}
