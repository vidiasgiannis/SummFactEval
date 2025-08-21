import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# === Configuration ===
# Set your paths here
input_csv = Path("../results/fenice_avg_vs_min/avg_vs_min_summary_thresholds.csv")  # 🔁 Set this to your actual CSV file path
output_png = input_csv.parent / "avg_vs_min_f1_plot.png"       # Output saved in the same folder

# === Load Data ===
df = pd.read_csv(input_csv)

# Pivot table: thresholds (rows) vs. aggregation method (columns)
pivot_df = df.pivot(index="threshold", columns="method", values="f1")

# === Plotting ===
plt.figure(figsize=(8, 5))
plt.plot(pivot_df.index, pivot_df["average"], marker='o', label="Average Score")
plt.plot(pivot_df.index, pivot_df["minimum"], marker='o', label="Minimum Score")
plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.title("F1 Score across Thresholds: Average vs. Minimum Aggregation")
plt.legend()
plt.grid(True)
plt.tight_layout()

# === Save Plot ===
plt.savefig(output_png, dpi=300)
print(f"Plot saved to: {output_png}")
