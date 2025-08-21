import os
import re
import pandas as pd
from pathlib import Path

def extract_transcript_statistics(folder_path, output_csv="transcript_statistics.csv"):
    stats = []

    for file in Path(folder_path).glob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()
            print(text)
        # Extract speaker turns assuming format 'XXXX (Role): Utterance'
        turns = re.findall(r"^.*?\(.*?\):\s*(.*)", text, re.MULTILINE)
        num_turns = len(turns)

        # Calculate token-level statistics
        token_counts = [len(turn.split()) for turn in turns if turn.strip()]
        total_tokens = sum(token_counts)
        avg_turn_length = total_tokens / num_turns if num_turns > 0 else 0
        max_turn_length = max(token_counts) if token_counts else 0
        min_turn_length = min(token_counts) if token_counts else 0

        stats.append({
            "Filename": file.name,
            "Number of Turns": num_turns,
            "Total Tokens": total_tokens,
            "Average Turn Length": round(avg_turn_length, 2),
            "Max Turn Length": max_turn_length,
            "Min Turn Length": min_turn_length
        })

    # Create and save dataframe
    df = pd.DataFrame(stats)
    output_path = Path(output_csv)
    df.to_csv(output_path, index=False)
    print(f"✅ Transcript statistics saved to: {output_path}")
    return df

# Example usage:
extract_transcript_statistics("../data/raw_dialogues", output_csv="../results/dataset_statistics/transcript_statistics.csv")
