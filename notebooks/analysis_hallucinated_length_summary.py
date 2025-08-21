import json
import math
from pathlib import Path
from typing import List, Dict, Any, Union, Optional, Iterable, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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


def _iter_docs(input_path: Union[str, Path]) -> Iterable[Tuple[str, List[dict]]]:
    """
    Yield (doc_id, records) pairs.
    - If input_path is a DIRECTORY: each *.json / *.jsonl / *.ndjson is a document; doc_id = filename prefix before first '_'.
    - If input_path is a FILE: load all; if 'document_id' exists, group by it; else doc_id='MERGED'.
    """
    p = Path(input_path)
    if p.is_dir():
        files = sorted(list(p.glob("*.json")) + list(p.glob("*.jsonl")) + list(p.glob("*.ndjson")))
        if not files:
            raise FileNotFoundError(f"No JSON/JSONL files found under: {p.resolve()}")
        for f in files:
            recs = _load_json_or_jsonl_to_list(f)
            doc_id = f.stem.split("_")[0] if "_" in f.stem else f.stem  # change to f.stem if you want full stem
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


# ======================= metric helpers =======================

def _finite(x) -> bool:
    return (x is not None) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _get_claim_scores(entry: Dict[str, Any]) -> List[Optional[float]]:
    """
    Return per-claim factuality scores for a chunk.
    Priority: entry['claim_factuality_scores'] -> alignments[i]['score'] -> [].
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


def _summary_word_count(entry: Dict[str, Any]) -> int:
    s = entry.get("hallucinated_summary", "")
    if not isinstance(s, str):
        return 0
    return len(s.split())


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = (weights > 0) & np.isfinite(values) & np.isfinite(weights)
    if not m.any():
        return np.nan
    return np.sum(values[m] * weights[m]) / np.sum(weights[m])


# ======================= build chunk table =======================

def build_chunk_level_table(
    input_path: Union[str, Path],
    label_factual: int = 1,
    label_hallu: int = 0,
) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per chunk and these columns:
      document_id, chunk_id, word_count, char_count,
      num_claims_total, num_hallu_claims, num_factual_claims,
      hallu_rate_chunk, avg_hallu_claim_score_chunk, avg_factual_claim_score_chunk,
      claims_per_100_words
    """
    rows = []

    for doc_id, records in _iter_docs(input_path):
        for entry in records:
            if not isinstance(entry, dict):
                continue

            wc = _summary_word_count(entry)
            cc = len(entry.get("hallucinated_summary", "") or "")

            y_true = entry.get("claim_true_labels", []) or []
            scores = _get_claim_scores(entry)
            y_true, scores = _truncate_to_min_len(y_true, scores)

            try:
                y_true = [int(v) for v in y_true]
            except Exception:
                continue

            num_total = len(y_true)
            hallu_vals, factual_vals = [], []
            for lbl, sc in zip(y_true, scores):
                if not _finite(sc):
                    continue
                sc = float(sc)
                if lbl == label_hallu:
                    hallu_vals.append(sc)
                elif lbl == label_factual:
                    factual_vals.append(sc)

            num_h = len(hallu_vals)
            num_f = len(factual_vals)
            hallu_rate = (num_h / num_total) if num_total else None
            avg_hallu = (sum(hallu_vals) / num_h) if num_h else None
            avg_factual = (sum(factual_vals) / num_f) if num_f else None
            density_100w = (num_total / wc * 100) if wc else None

            rows.append({
                "document_id": doc_id,
                "chunk_id": entry.get("chunk_id"),
                "word_count": wc,
                "char_count": cc,
                "num_claims_total": num_total,
                "num_hallu_claims": num_h,
                "num_factual_claims": num_f,
                "hallu_rate_chunk": None if hallu_rate is None else round(hallu_rate, 4),
                "avg_hallu_claim_score_chunk": None if avg_hallu is None else round(avg_hallu, 4),
                "avg_factual_claim_score_chunk": None if avg_factual is None else round(avg_factual, 4),
                "claims_per_100_words": None if density_100w is None else round(density_100w, 2),
            })

    return pd.DataFrame(rows)


# ======================= binning & aggregation =======================

def add_length_bins(
    df_chunks: pd.DataFrame,
    length_col: str = "word_count",
    use_quantiles: bool = True,
    n_bins: int = 4,
    custom_edges: Optional[List[float]] = None,
) -> pd.DataFrame:
    """
    Adds 'len_bin' to df_chunks based on summary length.
    - If custom_edges provided (e.g., [0,50,100,200,np.inf]), use those.
    - Else if use_quantiles=True, use quantile bins (e.g., quartiles).
    - Else, use equal-width bins (n_bins).
    """
    df = df_chunks.copy()
    x = df[length_col].fillna(0)

    if custom_edges is not None:
        edges = custom_edges
        labels = [f"[{edges[i]},{edges[i+1]})" for i in range(len(edges) - 1)]
        df["len_bin"] = pd.cut(x, bins=edges, labels=labels, include_lowest=True, right=False)
    elif use_quantiles:
        try:
            df["len_bin"] = pd.qcut(x, q=n_bins, duplicates="drop")
        except ValueError:
            df["len_bin"] = pd.cut(x, bins=n_bins, include_lowest=True)
    else:
        df["len_bin"] = pd.cut(x, bins=n_bins, include_lowest=True)

    return df


def aggregate_by_len_bin(df_binned: pd.DataFrame) -> pd.DataFrame:
    """
    Per length bin, compute:
      - counts: chunks, claims_total, hallu_claims, factual_claims
      - MICRO (claim-weighted):
          hallu_rate_micro,
          avg_hallu_score_micro (weighted by # hallu claims),
          avg_factual_score_micro (weighted by # factual claims)
      - MACRO-BY-CHUNK (each chunk counts once):
          hallu_rate_macro_chunk,
          avg_hallu_score_macro_chunk,
          avg_factual_score_macro_chunk
      - claims_per_100_words (mean per chunk)
    """
    g = df_binned.groupby("len_bin", dropna=False)

    # Counts
    agg_counts = g.agg(
        chunks=("chunk_id", "count"),
        claims_total=("num_claims_total", "sum"),
        hallu_claims=("num_hallu_claims", "sum"),
        factual_claims=("num_factual_claims", "sum"),
        mean_claims_per_100_words=("claims_per_100_words", "mean"),
    )

    # Micro
    micro = pd.DataFrame({
        "hallu_rate_micro": g.apply(lambda d: _weighted_mean(d["hallu_rate_chunk"], d["num_claims_total"])),
        "avg_hallu_score_micro": g.apply(lambda d: _weighted_mean(d["avg_hallu_claim_score_chunk"], d["num_hallu_claims"])),
        "avg_factual_score_micro": g.apply(lambda d: _weighted_mean(d["avg_factual_claim_score_chunk"], d["num_factual_claims"])),
    })

    # Macro-by-chunk
    macro = g.agg(
        hallu_rate_macro_chunk=("hallu_rate_chunk", "mean"),
        avg_hallu_score_macro_chunk=("avg_hallu_claim_score_chunk", "mean"),
        avg_factual_score_macro_chunk=("avg_factual_claim_score_chunk", "mean"),
    )

    out = agg_counts.join(micro).join(macro).reset_index()

    # Clean rounding
    for c in [
        "mean_claims_per_100_words",
        "hallu_rate_micro", "avg_hallu_score_micro", "avg_factual_score_micro",
        "hallu_rate_macro_chunk", "avg_hallu_score_macro_chunk", "avg_factual_score_macro_chunk"
    ]:
        if c in out.columns:
            out[c] = out[c].astype(float).round(4)

    return out


# ======================= visualization =======================

def make_plots(df_bins: pd.DataFrame, out_dir: Union[str, Path]):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = df_bins["len_bin"].astype(str)

    # Plot 1: Hallucination rate vs length bin
    fig1, ax1 = plt.subplots()
    ax1.plot(x, df_bins["hallu_rate_micro"], marker="o", label="Micro (claim-weighted)")
    ax1.plot(x, df_bins["hallu_rate_macro_chunk"], marker="o", linestyle="--", label="Macro-by-chunk")
    ax1.set_xlabel("Summary length bin")
    ax1.set_ylabel("Hallucination rate")
    ax1.set_title("Hallucination rate vs summary length")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(out_dir / "hallucination_rate_vs_length.png", dpi=160)

    # Plot 2: Avg hallucinated-claim score vs length bin
    fig2, ax2 = plt.subplots()
    ax2.plot(x, df_bins["avg_hallu_score_micro"], marker="o", label="Micro (claim-weighted)")
    ax2.plot(x, df_bins["avg_hallu_score_macro_chunk"], marker="o", linestyle="--", label="Macro-by-chunk")
    ax2.set_xlabel("Summary length bin")
    ax2.set_ylabel("Avg hallucinated-claim score")
    ax2.set_title("Avg hallucinated-claim score vs summary length")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out_dir / "avg_hallu_score_vs_length.png", dpi=160)

    # Plot 3 (optional but useful): Avg factual-claim score vs length bin
    fig3, ax3 = plt.subplots()
    ax3.plot(x, df_bins["avg_factual_score_micro"], marker="o", label="Micro (claim-weighted)")
    ax3.plot(x, df_bins["avg_factual_score_macro_chunk"], marker="o", linestyle="--", label="Macro-by-chunk")
    ax3.set_xlabel("Summary length bin")
    ax3.set_ylabel("Avg factual-claim score")
    ax3.set_title("Avg factual-claim score vs summary length")
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig(out_dir / "avg_factual_score_vs_length.png", dpi=160)


# ======================= driver =======================

def run_analysis(
    input_path: Union[str, Path],
    out_dir: Union[str, Path],
    label_factual: int = 1,
    label_hallu: int = 0,
    length_col: str = "word_count",
    use_quantiles: bool = True,
    n_bins: int = 4,
    custom_edges: Optional[List[float]] = None,
):
    """
    - Builds a chunk-level table with length & hallucination metrics
    - Bins by summary length
    - Aggregates micro & macro metrics per bin
    - Saves:
        * chunks_with_length_and_metrics.csv
        * length_bin_metrics.csv
        * 3 PNG plots in out_dir
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) chunk-level table
    df_chunks = build_chunk_level_table(
        input_path=input_path,
        label_factual=label_factual,
        label_hallu=label_hallu,
    )
    chunks_csv = out_dir / "chunks_with_length_and_metrics.csv"
    df_chunks.to_csv(chunks_csv, index=False)

    # 2) add length bins
    df_binned = add_length_bins(
        df_chunks=df_chunks,
        length_col=length_col,
        use_quantiles=use_quantiles,
        n_bins=n_bins,
        custom_edges=custom_edges,
    )

    # 3) aggregate per bin
    df_bins = aggregate_by_len_bin(df_binned)
    bins_csv = out_dir / "length_bin_metrics.csv"
    df_bins.to_csv(bins_csv, index=False)

    # 4) plots
    make_plots(df_bins, out_dir=out_dir)

    print("✅ Analysis complete.")
    print(f"  - Chunk table: {chunks_csv}")
    print(f"  - Bin metrics: {bins_csv}")
    print(f"  - Plots saved in: {out_dir}")


# ----------------- example CLI usage -----------------
if __name__ == "__main__":
    # OPTION A: directory with one JSON/JSONL per document
    run_analysis(
        input_path=r"..\data\factuality_scores\chunk_level\chunks_all_with_labels.json",
        out_dir=r"..\results\len_vs_hallucination",
        label_factual=1,   # set to 0 if your labels use 0=factual
        label_hallu=0,     # set to 1 if your labels use 1=hallucinated
        length_col="word_count",
        use_quantiles=True,  # use False with custom_edges to force fixed bins
        n_bins=4,
        custom_edges=None,   # e.g., [0, 50, 100, 200, float("inf")]
    )

