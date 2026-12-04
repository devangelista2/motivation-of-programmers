import pandas as pd
import numpy as np

from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from scipy.stats import chi2
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.multivariate.factor import Factor
from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.constants import (
    WEIMS_COLUMNS,
    JOB_ENJOYMENT_COL,
    GENDER_COL,
    BIRTHYEAR_COL,
    CURRENT_LOC_COL,
)


def _all_weims_item_columns() -> List[str]:
    return [col for cols in WEIMS_COLUMNS.values() for col in cols]


def median_split_job_enjoyment(df_sub: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduces the median split analysis described in RQ3.

    - Self-determined score per participant: IM + INTEG + IDEN
    - Non-self-determined score per participant: INTRO + EXT + AMO
    - Compare job enjoyment means above vs below median.
    """
    needed = ["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", JOB_ENJOYMENT_COL]
    d = df_sub.dropna(subset=needed).copy()

    d["W_SDM_ind"] = d["IM"] + d["INTEG"] + d["IDEN"]
    d["W_NSDM_ind"] = d["INTRO"] + d["EXT"] + d["AMO"]

    med_sdm = float(d["W_SDM_ind"].median())
    med_nsdm = float(d["W_NSDM_ind"].median())

    d["SDM_group"] = np.where(d["W_SDM_ind"] >= med_sdm, ">= median", "< median")
    d["NSDM_group"] = np.where(d["W_NSDM_ind"] >= med_nsdm, ">= median", "< median")

    out_rows = []

    for label, col in [
        ("Self-determined (IM+INTEG+IDEN)", "SDM_group"),
        ("Non-self-determined (INTRO+EXT+AMO)", "NSDM_group"),
    ]:
        grp = d.groupby(col)[JOB_ENJOYMENT_COL].agg(["count", "mean", "std"])
        out_rows.append(
            {
                "Split": label,
                "Below median (mean enjoyment)": float(grp.loc["< median", "mean"]),
                "Above median (mean enjoyment)": float(grp.loc[">= median", "mean"]),
                "N (below)": int(grp.loc["< median", "count"]),
                "N (above)": int(grp.loc[">= median", "count"]),
            }
        )

    return pd.DataFrame(out_rows)


def pearson_corr_table(df_sub: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
    - Correlation matrix (r)
    - Matrix of p-values
    """
    cols = ["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", JOB_ENJOYMENT_COL]
    d = df_sub.dropna(subset=cols).copy()

    r = pd.DataFrame(index=cols, columns=cols, dtype=float)
    p = pd.DataFrame(index=cols, columns=cols, dtype=float)

    for i in cols:
        for j in cols:
            rij, pij = stats.pearsonr(d[i].astype(float), d[j].astype(float))
            r.loc[i, j] = float(rij)
            p.loc[i, j] = float(pij)

    return r, p


def reliability_analysis(df: pd.DataFrame):
    results = {}

    for subscale, cols in WEIMS_COLUMNS.items():
        alpha = cronbach_alpha(df[cols])
        results[subscale] = alpha

    # Autonomous composite
    auto_cols = WEIMS_COLUMNS["IM"] + WEIMS_COLUMNS["INTEG"] + WEIMS_COLUMNS["IDEN"]
    results["AUTONOMOUS_COMPOSITE"] = cronbach_alpha(df[auto_cols])

    # Controlled composite
    ctrl_cols = WEIMS_COLUMNS["INTRO"] + WEIMS_COLUMNS["EXT"] + WEIMS_COLUMNS["AMO"]
    results["CONTROLLED_COMPOSITE"] = cronbach_alpha(df[ctrl_cols])

    return pd.Series(results, name="Cronbach_alpha")


def cronbach_alpha(df_items: pd.DataFrame) -> float:
    """
    Compute Cronbach's alpha for a set of items (columns).
    """
    df = df_items.dropna()
    k = df.shape[1]
    if k < 2:
        return np.nan

    item_variances = df.var(axis=0, ddof=1)
    total_score = df.sum(axis=1)
    total_variance = total_score.var(ddof=1)

    alpha = (k / (k - 1)) * (1 - (item_variances.sum() / total_variance))
    return float(alpha)


def average_interitem_correlation(df_items: pd.DataFrame) -> float:
    df = df_items.dropna()
    corr_matrix = df.corr()
    k = corr_matrix.shape[0]
    upper = corr_matrix.values[np.triu_indices(k, 1)]
    return float(np.mean(upper))


def interitem_analysis(df: pd.DataFrame):
    results = {}
    for subscale, cols in WEIMS_COLUMNS.items():
        results[subscale] = average_interitem_correlation(df[cols])
    return pd.Series(results, name="Avg_interitem_corr")


def regression_analysis(df: pd.DataFrame):
    cols = ["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", JOB_ENJOYMENT_COL]
    data = df[cols].dropna()

    X = data[["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO"]]
    X = sm.add_constant(X)
    y = data[JOB_ENJOYMENT_COL]

    model = sm.OLS(y, X).fit()
    return model


def regression_diagnostics_analysis(df: pd.DataFrame) -> Dict[str, object]:
    cols = ["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", JOB_ENJOYMENT_COL]
    data = df[cols].dropna().copy()

    X = data[["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO"]]
    X_const = sm.add_constant(X)
    y = data[JOB_ENJOYMENT_COL]

    ols_model = sm.OLS(y, X_const).fit()
    ols_hc3 = ols_model.get_robustcov_results(cov_type="HC3")

    vif = pd.DataFrame(
        {
            "variable": X_const.columns,
            "VIF": [
                variance_inflation_factor(X_const.values, i)
                for i in range(X_const.shape[1])
            ],
        }
    )

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(ols_model.resid, ols_model.model.exog)
    white_lm, white_lm_p, white_f, white_f_p = het_white(
        ols_model.resid, ols_model.model.exog
    )
    heteroskedasticity = pd.DataFrame(
        [
            {
                "test": "Breusch-Pagan LM",
                "statistic": float(bp_lm),
                "p_value": float(bp_lm_p),
            },
            {
                "test": "Breusch-Pagan F",
                "statistic": float(bp_f),
                "p_value": float(bp_f_p),
            },
            {
                "test": "White LM",
                "statistic": float(white_lm),
                "p_value": float(white_lm_p),
            },
            {
                "test": "White F",
                "statistic": float(white_f),
                "p_value": float(white_f_p),
            },
        ]
    )

    robust_summary = pd.DataFrame(
        {
            "coef": ols_hc3.params,
            "std_err_hc3": ols_hc3.bse,
            "t_hc3": ols_hc3.tvalues,
            "p_hc3": ols_hc3.pvalues,
        },
        index=X_const.columns,
    )

    ordinal_model = OrderedModel(y.astype(int), X, distr="logit")
    ordinal_res = ordinal_model.fit(method="bfgs", disp=False)
    ordinal_summary = pd.DataFrame(
        {
            "coef": ordinal_res.params,
            "std_err": ordinal_res.bse,
            "z": ordinal_res.tvalues,
            "p": ordinal_res.pvalues,
        }
    )

    return {
        "ols_model": ols_model,
        "robust_ols": ols_hc3,
        "vif": vif,
        "heteroskedasticity": heteroskedasticity,
        "robust_summary": robust_summary,
        "ordinal_model": ordinal_res,
        "ordinal_summary": ordinal_summary,
    }


def save_regression_diagnostic_plots(model, output_prefix: str) -> None:
    fitted = model.fittedvalues
    residuals = model.resid
    standardized = model.get_influence().resid_studentized_internal

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(fitted, residuals, alpha=0.7, edgecolor="none")
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Fitted values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Fitted")

    sm.qqplot(standardized, line="45", ax=axes[1], fit=True)
    axes[1].set_title("Q-Q Plot of Standardized Residuals")

    fig.tight_layout()
    fig.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)


def kmo_analysis(df_items: pd.DataFrame) -> Tuple[float, pd.Series]:
    data = df_items.dropna().astype(float)
    corr = data.corr().values
    inv_corr = np.linalg.inv(corr)

    partial = -inv_corr / np.sqrt(np.outer(np.diag(inv_corr), np.diag(inv_corr)))
    np.fill_diagonal(partial, 0.0)

    corr_sq = corr**2
    partial_sq = partial**2
    np.fill_diagonal(corr_sq, 0.0)
    np.fill_diagonal(partial_sq, 0.0)

    overall = float(corr_sq.sum() / (corr_sq.sum() + partial_sq.sum()))
    item_values = corr_sq.sum(axis=0) / (corr_sq.sum(axis=0) + partial_sq.sum(axis=0))
    item_kmo = pd.Series(item_values, index=data.columns, name="KMO")
    return overall, item_kmo


def bartlett_sphericity_test(df_items: pd.DataFrame) -> pd.Series:
    data = df_items.dropna().astype(float)
    n, p = data.shape
    corr = data.corr().values
    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        raise ValueError("Correlation matrix is not positive definite for Bartlett test.")

    statistic = -(n - 1 - ((2 * p + 5) / 6.0)) * logdet
    dof = p * (p - 1) / 2
    p_value = chi2.sf(statistic, dof)
    return pd.Series(
        {
            "chi_square": float(statistic),
            "df": float(dof),
            "p_value": float(p_value),
            "n_obs": float(n),
        },
        name="Bartlett_test",
    )


def exploratory_factor_analysis(
    df_items: pd.DataFrame, n_factors: int = 6
) -> Tuple[pd.DataFrame, pd.Series]:
    data = df_items.dropna().astype(float)
    factor_res = Factor(data, n_factor=n_factors, method="pa", smc=True).fit()
    factor_res.rotate("varimax")

    loadings = pd.DataFrame(
        factor_res.loadings,
        index=data.columns,
        columns=[f"Factor_{i}" for i in range(1, n_factors + 1)],
    )
    eigenvalues = pd.Series(
        factor_res.eigenvals[:n_factors],
        index=[f"Factor_{i}" for i in range(1, n_factors + 1)],
        name="Eigenvalue",
    )
    return loadings, eigenvalues


def construct_validity_analysis(df: pd.DataFrame) -> Dict[str, object]:
    item_cols = _all_weims_item_columns()
    items = df[item_cols].dropna().copy()

    kmo_overall, kmo_items = kmo_analysis(items)
    bartlett = bartlett_sphericity_test(items)
    efa_loadings, efa_eigenvalues = exploratory_factor_analysis(items, n_factors=6)

    return {
        "kmo_overall": kmo_overall,
        "kmo_items": kmo_items,
        "bartlett": bartlett,
        "efa_loadings": efa_loadings,
        "efa_eigenvalues": efa_eigenvalues,
    }


def icc_oneway_random(df_items: pd.DataFrame):
    df = df_items.dropna()
    k = df.shape[1]
    n = df.shape[0]

    grand_mean = df.values.mean()

    ss_between = k * ((df.mean(axis=1) - grand_mean) ** 2).sum()
    ss_within = ((df - df.mean(axis=1).values.reshape(-1, 1)) ** 2).sum().sum()

    ms_between = ss_between / (n - 1)
    ms_within = ss_within / (n * (k - 1))

    icc = (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)
    return float(icc)
