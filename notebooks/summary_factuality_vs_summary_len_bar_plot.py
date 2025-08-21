import pandas as pd
import matplotlib.pyplot as plt
import os

# 🔹 Input CSV path
csv_path = r"..\results\len_vs_hallucination\summary_length_bin_means_summary_level.csv"

# Read CSV
df = pd.read_csv(csv_path)

# Style settings for report
plt.style.use("seaborn-v0_8-whitegrid")
plt.figure(figsize=(8, 5))

# Define a strong blue color
bar_color = "#1f77b4"

# Create bar plot with narrower bars
bars = plt.bar(
    df["len_bin"], 
    df["mean_summary_factuality"], 
    color=bar_color, 
    edgecolor="black", 
    linewidth=0.8,
    width=0.55   # 🔹 reduced width
)

# Add value labels on top of bars
for bar, value in zip(bars, df["mean_summary_factuality"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.025,
        f"{value:.2f}",
        ha="center", va="bottom", fontsize=11, color=bar_color
    )

# Titles and labels (no bold, clean style)
plt.title("Summary Factuality vs Summary Length", fontsize=14, pad=15)
plt.xlabel("Summary Length Bin", fontsize=12)
plt.ylabel("Mean Summary Factuality", fontsize=12)

plt.ylim(0, 1.05)  # give extra space for labels
plt.xticks(fontsize=11)
plt.yticks(fontsize=11)

# Grid only on y-axis, lighter for report
plt.grid(axis="y", linestyle="--", alpha=0.5)

# Tight layout for report
plt.tight_layout()

# 🔹 Save plot to same folder as CSV
output_path = os.path.join(os.path.dirname(csv_path), "factuality_barplot.png")
plt.savefig(output_path, dpi=300, bbox_inches="tight")

plt.close()

print(f"Plot saved to: {output_path}")
