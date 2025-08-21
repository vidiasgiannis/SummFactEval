import json
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Directory and output files
INPUT_DIR = Path("../data/generated_summaries/cleaned_data")
OUTPUT_DIR = Path("../results/synthetic_dataset_statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILE_PER_TRANSCRIPT = OUTPUT_DIR / "per_transcript_summary_stats.csv"
FILE_GLOBAL = OUTPUT_DIR / "overall_summary_stats.csv"

def count_words(text):
    return len(text.split())

def analyze_summary_files(input_dir):
    rows = []

    for file in tqdm(list(input_dir.glob("*.json")), desc="Processing transcripts"):
        with open(file, "r") as f:
            data = json.load(f)

        for entry in data:
            chunk_id = entry.get("chunk_id")
            silver_summary = entry.get("summary", "")
            hallucinated_summary = entry.get("hallucinated_summary", "")

            rows.append({
                "transcript": file.stem,
                "chunk_id": chunk_id,
                "silver_word_count": count_words(silver_summary),
                "hallucinated_word_count": count_words(hallucinated_summary)
            })

    return pd.DataFrame(rows)

def main():
    df = analyze_summary_files(INPUT_DIR)

    # Group by transcript and compute stats
    per_transcript_stats = df.groupby("transcript").agg(
        total_chunks=("chunk_id", "count"),
        avg_silver_len=("silver_word_count", "mean"),
        avg_halluc_len=("hallucinated_word_count", "mean"),
        max_silver_len=("silver_word_count", "max"),
        max_halluc_len=("hallucinated_word_count", "max"),
        min_silver_len=("silver_word_count", "min"),
        min_halluc_len=("hallucinated_word_count", "min")
    ).reset_index()

    # Save per-transcript stats
    per_transcript_stats.to_csv(FILE_PER_TRANSCRIPT, index=False)

    # Also save global stats
    global_stats = {
        "Total Chunks": len(df),
        "Average Silver Summary Length": df["silver_word_count"].mean(),
        "Average Hallucinated Summary Length": df["hallucinated_word_count"].mean(),
        "Max Silver Summary Length": df["silver_word_count"].max(),
        "Max Hallucinated Summary Length": df["hallucinated_word_count"].max(),
        "Min Silver Summary Length": df["silver_word_count"].min(),
        "Min Hallucinated Summary Length": df["hallucinated_word_count"].min(),
    }
    pd.DataFrame([global_stats]).to_csv(FILE_GLOBAL, index=False)

    print(f"✅ Saved per-transcript stats to: {FILE_PER_TRANSCRIPT}")
    print(f"✅ Saved overall stats to: {FILE_GLOBAL}")

if __name__ == "__main__":
    main()
