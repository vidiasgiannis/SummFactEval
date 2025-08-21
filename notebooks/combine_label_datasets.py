import json
import os
from glob import glob

# Re-import necessary code and reprocess due to kernel reset
# Re-identify file paths
silver_files = sorted(glob("../data/factuality_scores/silver_summaries_full_transcript_context/*.json"))
hallucinated_files = sorted(glob("../data/factuality_scores/hallucinated_summaries_full_transcript_context/*.json"))

# Helper to load and label each entry
def load_and_label(file_paths, label_key, label_value):
    all_entries = []
    for path in file_paths:
        with open(path) as f:
            data = json.load(f)
            for entry in data:
                entry["label"] = label_value
                entry["factuality_score"] = entry.get(label_key, None)
                all_entries.append(entry)
    return all_entries

# Process each set of files
silver_entries = load_and_label(silver_files, "silver_factuality_score_full_context", 1)
hallucinated_entries = load_and_label(hallucinated_files, "hallucinated_factuality_score_full_context", 0)

# Combine all into one dataset
combined_data = silver_entries + hallucinated_entries

# Save the combined dataset for future analysis
output_path = "../data/labeled_datasets/combined_labeled_summaries.json"
with open(output_path, "w") as f:
    json.dump(combined_data, f, indent=2)

output_path  # Output file path to download the processed data

