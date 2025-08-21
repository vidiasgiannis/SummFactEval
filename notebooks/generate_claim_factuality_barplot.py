# generate_claim_factuality_barplot.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    # 🔹 Input CSV path (edit to your exact file)
    csv_path = r"..\results\len_vs_hallucination\summary_length_bin_means_claim_level.csv"

    # Read CSV
    df = pd.read_csv(csv_path)

    # Keep the len_bin order as in the file
    bins = df["len_bin"].tolist()

    factual = df["mean_claim_score_factual"].to_numpy()
    hallucinated = df["mean_claim_score_hallucinated"].to_numpy()

    # Style settings for report (same look & feel as before)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8, 5))

    bar_color_factual = "#1f77b4"   # blue (same as before)
    bar_color_hallu = "#ff7f0e"     # orange (matches the line chart in your image)

    x = np.arange(len(bins))
    width = 0.55  # slimmer bars as requested

    # Grouped bars
    bars_factual = ax.bar(
        x - width/2, factual,
        width=width/2, color=bar_color_factual,
        edgecolor="black", linewidth=0.8, label="Factual claims"
    )
    bars_hallu = ax.bar(
        x + width/2 - width/2, hallucinated,
        width=width/2, color=bar_color_hallu,
        edgecolor="black", linewidth=0.8, label="Hallucinated claims"
    )

    # Value labels on bars (no bold)
    def _annotate(bars, values):
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.025,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=11, color=bar.get_facecolor()
            )

    _annotate(bars_factual, factual)
    _annotate(bars_hallu, hallucinated)

    # Titles and labels (match the line graph wording; no bold)
    ax.set_title("Claim Factuality vs Summary Length (by Claim Type)", fontsize=14, pad=15)
    ax.set_xlabel("Summary Length Bin", fontsize=12)
    ax.set_ylabel("Mean Claim Factuality", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(bins, fontsize=11)
    ax.set_ylim(0, 1.05)  # headroom for labels
    ax.tick_params(axis="y", labelsize=11)

    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(frameon=True)

    fig.tight_layout()

    # 🔹 Save plot to same folder as CSV
    out_path = os.path.join(os.path.dirname(csv_path), "claim_factuality_barplot.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Plot saved to: {out_path}")
    print(f"Read data from: {csv_path}")

if __name__ == "__main__":
    main()
