import json
import pandas as pd
from difflib import get_close_matches
from collections import defaultdict
# Load input JSON file
INPUT_FILE = "..\data\hallucination_type\labeled_with_bert_ner.json"

with open(INPUT_FILE, 'r') as f:
    data = json.load(f)

# Prepare list to hold results
results = []

for item in data:
    claims = item.get("claims", [])
    alignments = item.get("alignments", [])
    true_labels = item.get("claim_true_labels", [])
    hallucinated = item.get("hallucinated_expressions", [])

    for h in hallucinated:
        matched_text = h.get("matched_claim")
        halluc_type = h.get("type")

        # Fuzzy match to find the closest claim
        match = get_close_matches(matched_text, claims, n=1, cutoff=0.6)
        if match:
            matched_claim = match[0]
            idx = claims.index(matched_claim)

            score = alignments[idx].get("score", None)
            true_label = true_labels[idx]

            results.append({
                "claim_index": idx,
                "claim_text": matched_claim,
                "matched_hallucination": matched_text,
                "hallucination_type": halluc_type,
                "true_label": true_label,
                "factuality_score": score
            })

# Create DataFrame
df = pd.DataFrame(results)

# ---- STEP 3: Focus on incorrect claims only (true_label == 0) ----
df_errors = df[df["true_label"] == 0].copy()

# ---- STEP 4: Aggregate scores by hallucination type ----
agg_data = defaultdict(list)

for _, row in df_errors.iterrows():
    htype = row["hallucination_type"]
    score = row["factuality_score"]
    if score is not None:
        agg_data[htype].append(score)

aggregated = []

for htype, scores in agg_data.items():
    aggregated.append({
        "hallucination_type": htype,
        "count": len(scores),
        "average_factuality_score": sum(scores) / len(scores) if scores else 0
    })

df_summary = pd.DataFrame(aggregated).sort_values(by="count", ascending=False)

# ---- STEP 5: Output Results ----
print("\nAggregated Factuality Scores for Incorrect Claims by Hallucination Type:\n")
print(df_summary)

# ---- Optional: Save to CSV for reporting ----
df_summary.to_csv("hallucination_type_factuality_scores.csv", index=False)
