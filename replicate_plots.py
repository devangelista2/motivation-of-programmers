import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def add_value_labels(ax, bars, fmt):
    ymax = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + ymax * 0.015,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=8,
        )


def style_axis(ax):
    ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    # ----------------------------
    # Data
    # ----------------------------
    gender_labels = ["Male", "Female", "Other"]
    gender_vals = [87.67, 7.33, 5.00]

    loc_labels = ["Italy", "Europe (not Italy)", "Asia", "North America", "Other"]
    loc_vals = [24.9, 52.9, 7.0, 14.8, 0.4]

    birth_labels = ["1973-1980", "1981-1988", "1989-1996", "1997-2004", "2005-2012"]
    birth_vals = [8.89, 23.31, 28.81, 26.27, 12.71]

    # Semantic-ish but sober, and printable
    gender_colors = ["#4C78A8", "#B279A2", "#9E9E9E"]
    loc_colors = ["#59A14F", "#4E79A7", "#F28E2B", "#E15759", "#9E9E9E"]
    birth_colors = ["#A6CEE3", "#1F78B4", "#B2DF8A", "#33A02C", "#FB9A99"]

    # ----------------------------
    # Figure (tight)
    # ----------------------------
    # Size is tuned to sit nicely in IEEE figure* when included at \textwidth
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)

    # Panel 1: Gender
    ax = axes[0]
    x = np.arange(len(gender_labels))
    bars = ax.bar(x, gender_vals, color=gender_colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Gender", fontsize=11)
    ax.set_ylabel("Percent (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(gender_labels)
    ax.set_ylim(0, 100)
    style_axis(ax)
    add_value_labels(ax, bars, "{:.1f}%")

    # Panel 2: Location
    ax = axes[1]
    x = np.arange(len(loc_labels))
    bars = ax.bar(x, loc_vals, color=loc_colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Current location (aggregated)", fontsize=11)
    ax.set_ylabel("Percent (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(loc_labels, rotation=20, ha="right")
    ax.set_ylim(0, 60)
    style_axis(ax)
    add_value_labels(ax, bars, "{:.1f}%")

    # Panel 3: Birth year bins
    ax = axes[2]
    x = np.arange(len(birth_labels))
    bars = ax.bar(x, birth_vals, color=birth_colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Birth year (binned)", fontsize=11)
    ax.set_ylabel("Percent (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(birth_labels, rotation=20, ha="right")
    ax.set_ylim(0, 35)
    style_axis(ax)
    add_value_labels(ax, bars, "{:.2f}%")

    # Export: vector PDF (best for LaTeX) + optional PNG
    fig.savefig("outputs/demographics_3panel.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        "outputs/demographics_3panel.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    print("Saved: demographics_3panel.pdf and demographics_3panel.png")

    # ----------------------------
    # 1) Correlation matrix (paste your values here if needed)
    # ----------------------------

    corr = pd.DataFrame(
        [
            [1.00, 0.50, 0.30, 0.33, -0.12, -0.21, 0.55],
            [0.50, 1.00, 0.38, 0.44, -0.13, -0.12, 0.46],
            [0.30, 0.38, 1.00, 0.56, 0.42, -0.03, 0.25],
            [0.33, 0.44, 0.56, 1.00, 0.17, 0.06, 0.20],
            [-0.12, -0.13, 0.42, 0.17, 1.00, -0.02, -0.10],
            [-0.21, -0.12, -0.03, 0.06, -0.02, 1.00, -0.40],
            [0.55, 0.46, 0.25, 0.20, -0.10, -0.40, 1.00],
        ],
        columns=["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", "Enjoy"],
        index=["IM", "INTEG", "IDEN", "INTRO", "EXT", "AMO", "Enjoy"],
    )

    # ----------------------------
    # 2) Mask upper triangle (cleaner)
    # ----------------------------

    # mask = np.triu(np.ones_like(corr, dtype=bool))

    # ----------------------------
    # 3) Plot
    # ----------------------------

    plt.figure(figsize=(6.8, 5.8))

    sns.heatmap(
        corr,
        # mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",  # Diverging, centered at zero
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )

    plt.title("Pearson Correlation Matrix", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    # ----------------------------
    # 4) Save high-quality outputs
    # ----------------------------

    plt.savefig("outputs/correlation_heatmap.pdf")  # Vector (best for LaTeX)
    plt.savefig("outputs/correlation_heatmap.png", dpi=600)  # High-res backup

    plt.show()


if __name__ == "__main__":
    main()
