# filename: evaluate_fenice_avg_vs_min_summary.py

import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

def load_json_or_jsonl(p: Path):
    txt = p.read_text(encoding="utf-8-sig")
    s = txt.lstrip()
    if not s:
        return []
    if s.startswith("["):
        return json.loads(s)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]

def compute_metrics(y_true, y_pred):
    # pos_label=1 means "hallucination"
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    acc       = accuracy_score(y_true, y_pred)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": acc}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to gpt4_predictions_full.json (JSON or JSONL)")
    ap.add_argument("--output-csv", required=True, help="Where to save the thresholds table (CSV)")
    args = ap.parse_args()

    input_path = Path(args.input)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    data = load_json_or_jsonl(input_path)
    if not data:
        raise ValueError("No data loaded. Check the input path/format.")

    rows = []
    for item in data:
        # Ground-truth summary label in your files: 0 = hallucinated, 1 = factual
        gt = item.get("label")
        if gt is None:
            continue

        # avg score provided as "factuality_score" (average over claims)
        avg_score = item.get("factuality_score")
        # min score from alignments[].score
        aligns = item.get("alignments", []) or []
        claim_scores = [a.get("score") for a in aligns if isinstance(a, dict) and a.get("score") is not None]
        min_score = float(min(claim_scores)) if claim_scores else None

        if avg_score is None or min_score is None:
            continue

        rows.append({
            "avg_score": float(avg_score),
            "min_score": float(min_score),
            # Remap: hallucination = 1, factual = 0
            "y_true": 1 if gt == 0 else 0
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No usable summaries found (missing scores/labels).")

    thresholds = np.round(np.arange(0.0, 1.001, 0.05), 2)
    results = []

    for method in ["avg_score", "min_score"]:
        scores = df[method].values
        y_true = df["y_true"].values  # 1 = hallucination, 0 = factual
        for t in thresholds:
            # Predict hallucination if score < t
            y_pred = (scores < t).astype(int)
            mets = compute_metrics(y_true, y_pred)
            TP = int(((y_pred == 1) & (y_true == 1)).sum())
            FP = int(((y_pred == 1) & (y_true == 0)).sum())
            TN = int(((y_pred == 0) & (y_true == 0)).sum())
            FN = int(((y_pred == 0) & (y_true == 1)).sum())
            results.append({
                "method": "average" if method == "avg_score" else "minimum",
                "threshold": float(t),
                "TP": TP, "FP": FP, "TN": TN, "FN": FN,
                **mets
            })

    res_df = pd.DataFrame(results)
    res_df.to_csv(output_csv, index=False)
    print(f"Threshold table saved: {output_csv}")

    # Quick F1 table
    print("\nQuick Comparison Table (F1 across thresholds)")
    print(res_df.pivot(index="threshold", columns="method", values="f1").round(4).fillna(""))

    # Best threshold per method
    for method in ["average", "minimum"]:
        sub = res_df[res_df["method"] == method]
        if sub.empty:
            print(f"No rows for method={method}")
            continue
        best = sub.sort_values("f1", ascending=False).iloc[0]
        print(f"Best {method}: threshold={best['threshold']:.2f} | "
              f"F1={best['f1']:.4f} | P={best['precision']:.4f} | R={best['recall']:.4f} | Acc={best['accuracy']:.4f}")

if __name__ == "__main__":
    main()
