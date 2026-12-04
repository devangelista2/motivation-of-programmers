import argparse
import pandas as pd

from src.constants import (
    WEIMS_COLUMNS,
    JOB_ENJOYMENT_COL,
    GENDER_COL,
    BIRTHYEAR_COL,
    CURRENT_LOC_COL,
)

from src.preprocess import (
    load_data,
    assert_required_columns,
    compute_subscales,
    filter_complete_weims,
)
from src.RQ1 import build_tables, demographics_summary
from src.RQ2 import compute_indices_from_means
from src.RQ3 import (
    median_split_job_enjoyment,
    pearson_corr_table,
    reliability_analysis,
    interitem_analysis,
    icc_oneway_random,
    regression_analysis,
    regression_diagnostics_analysis,
    save_regression_diagnostic_plots,
    construct_validity_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--xlsx",
        required=True,
        help='Path to "questionnaire_response.xlsx"',
    )
    parser.add_argument(
        "--save_csv",
        action="store_true",
        help="If set, save replication tables to CSV in the current directory.",
    )
    parser.add_argument(
        "--run_icc",
        action="store_true",
        help="If set, compute ICC(1,k) per subscale (optional advanced metric).",
    )
    args = parser.parse_args()

    # ----------------------------
    # Load + basic checks
    # ----------------------------
    df_raw = load_data(args.xlsx)
    assert_required_columns(df_raw)

    # Compute participant-level subscale scores
    df_sub = compute_subscales(df_raw)

    # Cleaning: require complete WEIMS items (matches the paper’s stated cleaning for incomplete entries)
    df_clean = filter_complete_weims(df_sub)

    # ----------------------------
    # Core replication (paper)
    # ----------------------------
    table_I, table_II = build_tables(df_clean)
    indices = compute_indices_from_means(table_I)
    rq3 = median_split_job_enjoyment(df_clean)
    corr_r, corr_p = pearson_corr_table(df_clean)

    # ----------------------------
    # Added psychometrics / robustness
    # ----------------------------
    alpha_series = reliability_analysis(df_clean)  # Cronbach alpha
    aic_series = interitem_analysis(df_clean)  # avg inter-item correlation

    # Optional: ICC per subscale (needs icc_oneway_random + WEIMS_COLUMNS)
    icc_series = None
    if args.run_icc:
        icc_vals = {}
        for subscale, cols in WEIMS_COLUMNS.items():
            icc_vals[subscale] = icc_oneway_random(df_clean[cols])
        icc_series = pd.Series(icc_vals, name="ICC_1k")

    # Regression (predicting job enjoyment from the 6 subscales)
    reg_model = regression_analysis(df_clean)
    reg_diag = regression_diagnostics_analysis(df_clean)
    validity = construct_validity_analysis(df_clean)

    # ----------------------------
    # Print to console
    # ----------------------------
    # Demographics summaries
    demo = demographics_summary(df_clean)
    if demo:
        print("\n=== Demographics summaries (percent) ===")
        for name, series in demo.items():
            print(f"\n-- {name} --")
            print(series)

    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 40)

    print("\n=== Sample sizes ===")
    print(f"Raw rows: {len(df_raw)}")
    print(f"After requiring complete WEIMS items: {len(df_clean)}")
    n_corr = df_clean.dropna(
        subset=["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", JOB_ENJOYMENT_COL]
    ).shape[0]
    print(
        f"Rows with complete WEIMS + job enjoyment (for correlations/regression): {n_corr}"
    )

    print("\n=== Table I (Descriptive statistics) ===")
    print(table_I.round(2))

    print("\n=== Table II (Distribution shape) ===")
    print(table_II.round(2))

    print("\n=== Indices ===")
    for k, v in indices.items():
        print(f"{k} = {v:.2f}")

    print("\n=== RQ3 Median split (Job enjoyment) ===")
    print(rq3.round(2))

    print("\n=== Pearson correlations (r) ===")
    print(corr_r.round(2))

    print("\n=== Pearson correlations (p-values) ===")
    print(corr_p.apply(lambda col: col.map(lambda x: f"{x:.3g}")))

    print("\n=== Reliability (Cronbach alpha) ===")
    print(alpha_series.round(3))

    print("\n=== Average Inter-Item Correlation ===")
    print(aic_series.round(3))

    if icc_series is not None:
        print("\n=== ICC(1,k) per subscale ===")
        print(icc_series.round(3))

    print("\n=== Multiple Regression: Predicting Job Enjoyment ===")
    print(reg_model.summary())

    print("\n=== Regression Diagnostics: VIF ===")
    print(reg_diag["vif"].round(3).to_string(index=False))

    print("\n=== Regression Diagnostics: Heteroskedasticity tests ===")
    print(reg_diag["heteroskedasticity"].round(4).to_string(index=False))

    print("\n=== Robustness Check: OLS with HC3 standard errors ===")
    print(reg_diag["robust_summary"].round(4))

    print("\n=== Robustness Check: Ordinal Logit Sensitivity Analysis ===")
    print(reg_diag["ordinal_summary"].round(4))

    print("\n=== Construct Validity: KMO ===")
    print(f"Overall KMO = {validity['kmo_overall']:.3f}")
    print(validity["kmo_items"].round(3))

    print("\n=== Construct Validity: Bartlett test ===")
    print(validity["bartlett"].round(4))

    print("\n=== Construct Validity: Exploratory Factor Analysis loadings ===")
    print(validity["efa_loadings"].round(3))

    # ----------------------------
    # Save outputs
    # ----------------------------
    if args.save_csv:
        # Core replication outputs
        table_I.to_csv("outputs/table_I_descriptives.csv")
        table_II.to_csv("outputs/table_II_shape.csv")

        # Indices as a small CSV
        pd.Series(indices, name="value").to_csv("outputs/indices.csv")

        rq3.to_csv("outputs/rq3_median_split.csv", index=False)
        corr_r.to_csv("outputs/table_IV_correlations_r.csv")
        corr_p.to_csv("outputs/table_IV_correlations_p.csv")

        # New outputs
        alpha_series.to_csv("outputs/reliability_cronbach_alpha.csv", header=True)
        aic_series.to_csv("outputs/avg_interitem_correlation.csv", header=True)

        if icc_series is not None:
            icc_series.to_csv("outputs/icc_1k.csv", header=True)

        # Regression summary: save as text (best format)
        with open(
            "outputs/regression_job_enjoyment_summary.txt", "w", encoding="utf-8"
        ) as f:
            f.write(str(reg_model.summary()))

        # Also save regression coefficients as CSV (easy to cite in paper)
        reg_params = pd.DataFrame(
            {
                "coef": reg_model.params,
                "std_err": reg_model.bse,
                "t": reg_model.tvalues,
                "p": reg_model.pvalues,
            }
        )
        reg_params.to_csv("outputs/regression_job_enjoyment_coefficients.csv")
        reg_diag["vif"].to_csv("outputs/regression_job_enjoyment_vif.csv", index=False)
        reg_diag["heteroskedasticity"].to_csv(
            "outputs/regression_job_enjoyment_heteroskedasticity.csv", index=False
        )
        reg_diag["robust_summary"].to_csv(
            "outputs/regression_job_enjoyment_hc3_coefficients.csv"
        )
        with open(
            "outputs/regression_job_enjoyment_ordinal_logit_summary.txt",
            "w",
            encoding="utf-8",
        ) as f:
            f.write(str(reg_diag["ordinal_model"].summary()))
        reg_diag["ordinal_summary"].to_csv(
            "outputs/regression_job_enjoyment_ordinal_logit_coefficients.csv"
        )
        save_regression_diagnostic_plots(
            reg_diag["ols_model"], "outputs/regression_job_enjoyment_diagnostics"
        )

        pd.Series(
            {"overall_kmo": validity["kmo_overall"]}, name="value"
        ).to_csv("outputs/kmo_overall.csv")
        validity["kmo_items"].to_csv("outputs/kmo_items.csv", header=True)
        validity["bartlett"].to_csv("outputs/bartlett_test.csv", header=True)
        validity["efa_loadings"].to_csv("outputs/efa_loadings.csv")
        validity["efa_eigenvalues"].to_csv("outputs/efa_eigenvalues.csv", header=True)

        # Save demographics if present
        for name, series in demo.items():
            series.to_csv(f"outputs/demographics_{name}.csv", header=True)

        print("\nSaved outputs:")
        print("- outputs/table_I_descriptives.csv")
        print("- outputs/table_II_shape.csv")
        print("- outputs/indices.csv")
        print("- outputs/rq3_median_split.csv")
        print("- outputs/table_IV_correlations_r.csv")
        print("- outputs/table_IV_correlations_p.csv")
        print("- outputs/reliability_cronbach_alpha.csv")
        print("- outputs/avg_interitem_correlation.csv")
        print("- outputs/regression_job_enjoyment_summary.txt")
        print("- outputs/regression_job_enjoyment_coefficients.csv")
        print("- outputs/regression_job_enjoyment_vif.csv")
        print("- outputs/regression_job_enjoyment_heteroskedasticity.csv")
        print("- outputs/regression_job_enjoyment_hc3_coefficients.csv")
        print("- outputs/regression_job_enjoyment_ordinal_logit_summary.txt")
        print("- outputs/regression_job_enjoyment_ordinal_logit_coefficients.csv")
        print("- outputs/regression_job_enjoyment_diagnostics.png")
        print("- outputs/regression_job_enjoyment_diagnostics.pdf")
        print("- outputs/kmo_overall.csv")
        print("- outputs/kmo_items.csv")
        print("- outputs/bartlett_test.csv")
        print("- outputs/efa_loadings.csv")
        print("- outputs/efa_eigenvalues.csv")
        if icc_series is not None:
            print("- outputs/icc_1k.csv")
        for name in demo.keys():
            print(f"- outputs/demographics_{name}.csv")


if __name__ == "__main__":
    main()
