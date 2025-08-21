#!/usr/bin/env python3
"""
Evaluate claim-level metrics for Fenice and a model from the SAME file.

Assumptions (per JSON/JSONL item):
- Ground truth claims:        "claim_true_labels" -> list[int]
- Fenice predictions:         "claim_pred_labels" -> list[int]
- Model predictions (same across files): "gpt4_claim_pred_labels" -> list[int]

Outputs a JSON with precision, recall, F1, accuracy, TP/FP/TN/FN for BOTH
Fenice and the model, per input file. Skips any chunks with length mismatch
(but reports the count).

Usage examples:
  # Single file (e.g., gpt-4.1)
  python evaluate_claim_level_fenice_vs_model.py \
    --inputs ../data/gpt_models_preds/gpt-4.1_predictions_full.jsonl \
    --output ../results/confusion_matrix/claim_level_fenice_vs_gpt41.json

  # Multiple files at once (4o, 4.1, 4o-turbo, 4o-mini)
  python evaluate_claim_level_fenice_vs_model.py \
    --inputs \
      ../data/gpt_models_preds/gpt4o_predictions_full.jsonl \
      ../data/gpt_models_preds/gpt-4.1_predictions_full.jsonl \
      ../data/gpt_models_preds/gpt4o-turbo_predictions_full.jsonl \
      ../data/gpt_models_preds/gpt4omini_predictions_full.jsonl \
    --output ../results/confusion_matrix/claim_level_fenice_vs_models.json
"""

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

MODEL_PRED_KEY_DEFAULT = "gpt4_claim_pred_labels"  # same across your files

def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load JSON array or JSONL lines."""
    with open(path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    s = text.lstrip()
    if not s:
        return []
    if s.startswith("["):
        data = json.loads(s)
        if isinstance(data, dict):
            return [data]
        return list(data)
    # JSONL
    return [json.loads(line) for line in text.splitlines() if line.strip()]

def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc       = (tp + tn) / max(tp + fp + tn + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn
    }

def eval_from_file(path: Path, model_pred_key: str) -> Dict[str, Any]:
    data = load_json_or_jsonl(path)

    fen_tp = fen_fp = fen_tn = fen_fn = 0
    mdl_tp = mdl_fp = mdl_tn = mdl_fn = 0
    mismatches = 0
    pairs_count = 0

    for ex in data:
        y_true = ex.get("claim_true_labels", [])
        fenice = ex.get("claim_pred_labels", [])
        model  = ex.get(model_pred_key, [])

        if not (isinstance(y_true, list) and isinstance(fenice, list) and isinstance(model, list)):
            mismatches += 1
            continue

        n = min(len(y_true), len(fenice), len(model))
        if not (len(y_true) == len(fenice) == len(model)):
            mismatches += 1  # we’ll skip the extra tail to stay aligned

        for i in range(n):
            t, pf, pm = y_true[i], fenice[i], model[i]

            # Fenice
            if pf == 1 and t == 1: fen_tp += 1
            elif pf == 1 and t == 0: fen_fp += 1
            elif pf == 0 and t == 0: fen_tn += 1
            elif pf == 0 and t == 1: fen_fn += 1

            # Model
            if pm == 1 and t == 1: mdl_tp += 1
            elif pm == 1 and t == 0: mdl_fp += 1
            elif pm == 0 and t == 0: mdl_tn += 1
            elif pm == 0 and t == 1: mdl_fn += 1

        pairs_count += n

    return {
        "fenice@0.85": compute_metrics(fen_tp, fen_fp, fen_tn, fen_fn) | {
            "claim_pairs_evaluated": fen_tp + fen_fp + fen_tn + fen_fn
        },
        "model": compute_metrics(mdl_tp, mdl_fp, mdl_tn, mdl_fn) | {
            "claim_pairs_evaluated": mdl_tp + mdl_fp + mdl_tn + mdl_fn
        },
        "diagnostics": {
            "items_total": len(data),
            "items_with_len_mismatch": mismatches,
            "pairs_compared": pairs_count
        }
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="One or more JSON/JSONL files with fenice + model preds.")
    ap.add_argument("--output", required=True, help="Where to save the metrics JSON.")
    ap.add_argument("--model-pred-key", default=MODEL_PRED_KEY_DEFAULT,
                    help=f"Model predictions key in each file (default: {MODEL_PRED_KEY_DEFAULT})")
    args = ap.parse_args()

    results = {}
    for p in args.inputs:
        path = Path(p)
        if not path.exists():
            print(f"⚠️ File not found: {path}")
            continue
        res = eval_from_file(path, args.model_pred_key)
        results[path.stem] = res  # use filename stem as key (e.g., gpt-4.1_predictions_full)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"✅ Saved metrics to {args.output}")

if __name__ == "__main__":
    main()
