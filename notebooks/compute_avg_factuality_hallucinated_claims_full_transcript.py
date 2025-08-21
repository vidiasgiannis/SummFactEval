import json
import math
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Iterable

import pandas as pd


# ---------- loaders ----------

def _load_json_or_jsonl_to_list(path: Union[str, Path]) -> List[dict]:
    """Load a JSON array/object or JSONL/NDJSON into a list of dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    suf = path.suffix.lower()
    if suf in {".jsonl", ".ndjson"}:
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unrecognized JSON structure in {path}: {type(data)}")


def _iter_input(input_path: Union[str, Path]) -> Iterable[tuple]:
    """
    Yield (doc_id, records) pairs.

    - If input_path is a DIRECTORY: each *.json / *.jsonl / *.ndjson is a document.
      doc_id is filename stem prefix (before first '_'); change below if you want full stem.
    - If input_path is a FILE: load all records; if 'document_id' present, group by it,
      otherwise treat entire file as a single document 'MERGED'.
    """
    p = Path(input_path)
    if p.is_dir():
        files = sorted(list(p.glob("*.json")) + list(p.glob("*.jsonl")) + list(p.glob("*.ndjson")))
        if not files:
            raise FileNotFoundError(f"No JSON/JSONL files found under: {p.resolve()}")
        for f in files:
            recs = _load_json_or_jsonl_to_list(f)
            doc_id = f.stem.split("_")[0] if "_" in f.stem else f.stem  # <-- change to f.stem for full stem
            yield (doc_id, recs)
    else:
        recs = _load_json_or_jsonl_to_list(p)
        if any(isinstance(r, dict) and "document_id" in r for r in recs):
            by_doc: Dict[str, List[dict]] = {}
            for r in recs:
                if isinstance(r, dict):
                    did = str(r.get("document_id", "UNKNOWN"))
                    by_doc.setdefault(did, []).append(r)
            for did, rows in by_doc.items():
                yield (did, rows)
        else:
            yield ("MERGED", recs)


# ---------- per-claim score helpers ----------

def _get_claim_scores(entry: Dict[str, Any]) -> List[Optional[float]]:
    """
    Return per-claim factuality scores for a chunk:
      1) entry['claim_factuality_scores'] (preferred)
      2) fallback: [a['score'] for a in entry['alignments']]
    """
    if isinstance(entry.get("claim_factuality_scores"), list):
        out = []
        for x in entry["claim_factuality_scores"]:
            try:
                out.append(float(x) if x is not None else float("nan"))
            except (TypeError, ValueError):
                out.append(float("nan"))
        return out

    aligns = entry.get("alignments", [])
    if isinstance(aligns, list) and aligns and isinstance(aligns[0], dict) and "score" in aligns[0]:
        out = []
        for a in aligns:
            try:
                out.append(float(a.get("score", float("nan"))))
            except (TypeError, ValueError):
                out.append(float("nan"))
        return out

    return []


def _truncate_to_min_len(a: List[Any], b: List[Any]) -> (List[Any], List[Any]):
    m = min(len(a), len(b))
    return a[:m], b[:m]


def _finite(x) -> bool:
    return (x is not None) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _safe_mean(vals: List[float]) -> Optional[float]:
    vals = [v for v in vals if _finite(v)]
    if not vals:
        return None
    return sum(vals) / len(vals)


# ---------- main aggregation (FACTUAL only) ----------

def aggregate_factual_full_transcript(
    input_path: Union[str, Path],
    out_csv: Union[str, Path],
    label_factual: int = 1,  # set to 0 if your dataset uses 0 = factual
):
    """
    Document-level aggregation (full transcript basis) for factual claims only.

    Output CSV columns (per document + final ALL row):
      document_id, num_chunks, num_claims_total, num_factual_claims,
      factual_claim_avg_micro, factual_claim_avg_macro_chunk, factual_rate
    """
    doc_rows = []

    # Overall accumulators
    overall = {
        "num_chunks": 0,
        "num_claims_total": 0,
        "sum_factual_scores": 0.0,
        "cnt_factual_scores": 0,
        "chunk_avgs_factual": [],
        "num_factual_claims": 0,
    }

    for doc_id, records in _iter_input(input_path):
        num_chunks = 0
        total_claims = 0

        sum_fact = 0.0
        cnt_fact = 0
        chunk_avgs_fact: List[float] = []
        num_fact_claims = 0

        for entry in records:
            if not isinstance(entry, dict):
                continue
            num_chunks += 1

            y_true = entry.get("claim_true_labels", []) or []
            scores = _get_claim_scores(entry)
            y_true, scores = _truncate_to_min_len(y_true, scores)

            # coerce labels
            try:
                y_true = [int(v) for v in y_true]
            except Exception:
                continue

            total_claims += len(y_true)

            # collect factual-only scores (finite)
            fact_vals = []
            for lbl, sc in zip(y_true, scores):
                if lbl == label_factual and _finite(sc):
                    fact_vals.append(float(sc))

            if fact_vals:
                s = sum(fact_vals); c = len(fact_vals)
                sum_fact += s; cnt_fact += c; num_fact_claims += c
                chunk_avgs_fact.append(s / c)

        fact_micro = (sum_fact / cnt_fact) if cnt_fact else None
        fact_macro = _safe_mean(chunk_avgs_fact)
        factual_rate = (num_fact_claims / total_claims) if total_claims else None

        doc_rows.append({
            "document_id": doc_id,
            "num_chunks": num_chunks,
            "num_claims_total": total_claims,
            "num_factual_claims": num_fact_claims,
            "factual_claim_avg_micro": None if fact_micro is None else round(fact_micro, 4),
            "factual_claim_avg_macro_chunk": None if fact_macro is None else round(fact_macro, 4),
            "factual_rate": None if factual_rate is None else round(factual_rate, 4),
        })

        # overall
        overall["num_chunks"] += num_chunks
        overall["num_claims_total"] += total_claims
        overall["sum_factual_scores"] += sum_fact
        overall["cnt_factual_scores"] += cnt_fact
        overall["chunk_avgs_factual"].extend(chunk_avgs_fact)
        overall["num_factual_claims"] += num_fact_claims

    # overall row
    all_micro = (overall["sum_factual_scores"] / overall["cnt_factual_scores"]) if overall["cnt_factual_scores"] else None
    all_macro = _safe_mean(overall["chunk_avgs_factual"])
    all_rate  = (overall["num_factual_claims"] / overall["num_claims_total"]) if overall["num_claims_total"] else None

    doc_rows.append({
        "document_id": "ALL",
        "num_chunks": overall["num_chunks"],
        "num_claims_total": overall["num_claims_total"],
        "num_factual_claims": overall["num_factual_claims"],
        "factual_claim_avg_micro": None if all_micro is None else round(all_micro, 4),
        "factual_claim_avg_macro_chunk": None if all_macro is None else round(all_macro, 4),
        "factual_rate": None if all_rate is None else round(all_rate, 4),
    })

    # write CSV
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "document_id",
        "num_chunks",
        "num_claims_total",
        "num_factual_claims",
        "factual_claim_avg_micro",
        "factual_claim_avg_macro_chunk",
        "factual_rate",
    ]
    pd.DataFrame(doc_rows, columns=cols).to_csv(out_csv, index=False)
    print(f"✅ Wrote {len(doc_rows)-1} document rows + 1 ALL row → {out_csv.resolve()}")


# ---- example usage ----
if __name__ == "__main__":
    # Option A: point to a DIRECTORY with one file per document
    aggregate_factual_full_transcript(
        input_path=r"../data/hallucination_type/",
        out_csv=r"../results/hallucinated_summaries_full_transcript/claim_level.csv",
        label_factual=0,  # change to 0 if your labels use 0 = factual
    )

