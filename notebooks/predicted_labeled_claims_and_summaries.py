import json
import argparse
from pathlib import Path
from typing import List, Optional


SUMMARY_SCORE_KEYS = [
    "hallucinated_factuality_score_full_context",
    "factuality_score",
    "hallucinated_factuality_score",
]


def load_json_array(path: Path) -> List[dict]:
    """Load a JSON file expected to be a list of objects."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Input must be a JSON array. Got {type(data)} from {path}")
    return data


def choose_summary_score(entry: dict) -> Optional[float]:
    for k in SUMMARY_SCORE_KEYS:
        if k in entry:
            try:
                return float(entry[k])
            except (TypeError, ValueError):
                pass
    return None


def get_claim_scores(entry: dict, alignments_only: bool) -> List[Optional[float]]:
    """
    Return per-claim scores.
    - If alignments_only=True -> use alignments[i]['score'] only.
    - Else -> prefer claim_factuality_scores, fallback to alignments[i]['score'].
    """
    if not alignments_only:
        if isinstance(entry.get("claim_factuality_scores"), list):
            out = []
            for v in entry["claim_factuality_scores"]:
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    out.append(None)
            return out

    aligns = entry.get("alignments", [])
    out = []
    if isinstance(aligns, list):
        for a in aligns:
            try:
                out.append(float(a.get("score", 0.0)))
            except (TypeError, ValueError):
                out.append(None)
    return out


def predict_claim_labels(
    entry: dict,
    threshold: float,
    alignments_only: bool = False,
    skip_document: bool = False,
) -> List[int]:
    """
    Produce claim_pred_labels for a single entry given a threshold.
    If skip_document=True and alignments are used, claims with source_passage == 'DOCUMENT' are forced to 0.
    """
    scores = get_claim_scores(entry, alignments_only=alignments_only)

    preds: List[int] = []
    if alignments_only:
        aligns = entry.get("alignments", [])
        for i, sc in enumerate(scores):
            sp = ""
            if i < len(aligns) and isinstance(aligns[i], dict):
                sp = aligns[i].get("source_passage", "") or ""
            if sc is None:
                preds.append(0)
            else:
                pred = 1 if sc >= threshold else 0
                if skip_document and sp == "DOCUMENT":
                    pred = 0
                preds.append(pred)
    else:
        # Using claim_factuality_scores (preferred) or fallback alignments without special DOC handling
        for sc in scores:
            if sc is None:
                preds.append(0)
            else:
                preds.append(1 if sc >= threshold else 0)

    # If the entry has a 'claims' list and lengths differ, truncate to the shorter length
    n_claims = len(entry.get("claims", [])) if isinstance(entry.get("claims"), list) else len(preds)
    if len(preds) != n_claims:
        n = min(len(preds), n_claims)
        preds = preds[:n]

    return preds


def predict_summary_label(entry: dict, threshold: float) -> int:
    sc = choose_summary_score(entry)
    return 1 if (sc is not None and sc >= threshold) else 0


def main():
    ap = argparse.ArgumentParser(description="Make predicted labels at claim and summary level for one or more thresholds.")
    ap.add_argument("--input", required=True, help="Path to input JSON array file")
    ap.add_argument("--outdir", required=True, help="Directory to write outputs")
    ap.add_argument(
        "--thresholds", nargs="+", type=float, required=True,
        help="One or more thresholds, e.g. --thresholds 0.90 0.95 1.00"
    )
    ap.add_argument(
        "--alignments-only", action="store_true",
        help="Use only alignments[i].score for claim predictions (ignore claim_factuality_scores if present)."
    )
    ap.add_argument(
        "--skip-document", action="store_true",
        help="(Only with --alignments-only) Force claims with source_passage == 'DOCUMENT' to 0."
    )
    args = ap.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_json_array(input_path)

    for thr in args.thresholds:
        # Create a fresh deep-ish copy per file; we’ll keep structure but only mutate/add pred labels
        out_items: List[dict] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            new_entry = dict(entry)  # shallow copy is enough; we overwrite/attach preds

            # Claim predictions
            claim_preds = predict_claim_labels(
                entry,
                threshold=thr,
                alignments_only=args.alignments_only,
                skip_document=args.skip_document,
            )
            new_entry["claim_pred_labels"] = claim_preds

            # Summary prediction
            new_entry["summary_pred_label"] = predict_summary_label(entry, threshold=thr)

            out_items.append(new_entry)

        # Name like your original: predicted_labeled_claims_and_summaries_0.90.json
        suffix = f"{thr:.2f}".replace(".", "_")
        out_path = outdir / f"predicted_labeled_claims_and_summaries_{suffix}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(out_items, f, ensure_ascii=False, indent=2)

        print(f"✔ Predictions saved to: {out_path}")


if __name__ == "__main__":
    main()
