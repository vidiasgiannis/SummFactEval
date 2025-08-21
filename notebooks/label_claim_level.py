import json
import os
from typing import List

# Path to the concatenated JSON file
input_path = "../data/combined_datasets/combined_labeled_summaries.json"
output_path = "../data/combined_datasets/labeled_claims.json"

# Heuristic threshold
ALIGNMENT_THRESHOLD = 0.85

# Load the concatenated data
with open(input_path, "r") as f:
    data = json.load(f)

# Apply heuristic labeling
for entry in data:
    claims = entry.get("claims", [])
    alignments = entry.get("alignments", [])
    
    # Initialize claim labels
    claim_labels = []

    # Silver summaries → all claims are factual
    if "silver_factuality_score_full_context" in entry:
        claim_labels = [1] * len(claims)

    # Hallucinated summaries → apply alignment-based heuristic
    elif "hallucinated_factuality_score_full_context" in entry:
        for align in alignments:
            score = align.get("score", 0)
            passage = align.get("source_passage", "")
            # Heuristic: high alignment score & not just "DOCUMENT"
            if score >= ALIGNMENT_THRESHOLD and passage != "DOCUMENT":
                claim_labels.append(1)
            else:
                claim_labels.append(0)

    # Add to entry
    entry["claim_true_labels"] = claim_labels

# Save the new labeled JSON file
with open(output_path, "w") as f:
    json.dump(data, f, indent=2)

output_path  # Return path for user download
