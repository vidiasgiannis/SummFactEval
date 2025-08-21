#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Per-type sensitivity (recall), restricted precision, F1, and factuality context.

Per type t (among TRUE hallucinated claims of type t):
  support = # true hallucinated claims of type t with a prediction
  TP = predicted as hallucination (pred_is_factual == 0)
  FN = predicted as factual (pred_is_factual == 1)
  recall = TP / (TP + FN)

Restricted precision uses a shared negative pool (since no predicted types):
  FP_restricted = # factual claims predicted as hallucination
  precision_restricted = TP / (TP + FP_restricted)

Factuality context (chunk-level):
  avg_factuality_all = average of item-level `factuality_score` across UNIQUE chunks
                       that contain true hallucinations of type t (TP+FN).
  avg_factuality_TP  = average of `factuality_score` across UNIQUE chunks
                       that contain true hallucinations of type t that were correctly
                       predicted as hallucination (TP).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

CANONICAL_TYPES = {"abstract", "number", "date", "temporal"}

def norm_type(x: Any) -> str:
    s = str(x).strip().lower()
    return {
        "numbers": "number", "numeric": "number",
        "dates": "date",
        "time": "temporal", "temporal": "temporal",
        "abstract": "abstract",
        "factual": "factual", "": "factual", "none": "factual",
    }.get(s, s)

def flatten(items: List[Dict[str, Any]]) -> pd.DataFrame:
    """One row per claim with only the fields we actually need."""
    rows = []
    for it in items:
        claims = it.get("claims", [])
        y_true = it.get("claim_true_labels", [])
        y_pred = it.get("claim_pred_labels", [])
        ctypes = it.get("claim_type_labels", [])
        n = len(claims)  # keep it simple: actual claims only
        for i in range(n):
            rows.append({
                "chunk_id": it.get("chunk_id"),
                "true_is_factual": (int(y_true[i]) if i < len(y_true) and pd.notna(y_true[i]) else pd.NA),
                "pred_is_factual": (int(y_pred[i]) if i < len(y_pred) and pd.notna(y_pred[i]) else pd.NA),
                "claim_type": norm_type(ctypes[i] if i < len(ctypes) else "factual"),
                # needed for avg_factuality_* at chunk level
                "chunk_factuality_score": it.get("factuality_score", np.nan),
            })
    return pd.DataFrame(rows)

def overall_metrics(d: pd.DataFrame) -> pd.DataFrame:
    df = d[d["true_is_factual"].isin([0,1]) & d["pred_is_factual"].isin([0,1])]
    if df.empty:
        return pd.DataFrame([{"TP":0,"FP":0,"TN":0,"FN":0,"precision":0.0,"recall":0.0,"f1":0.0,"num_claims":0}])
    y_true = df["true_is_factual"].astype(int)
    y_pred = df["pred_is_factual"].astype(int)
    TP = int(((y_true==1)&(y_pred==1)).sum())
    TN = int(((y_true==0)&(y_pred==0)).sum())
    FP = int(((y_true==0)&(y_pred==1)).sum())
    FN = int(((y_true==1)&(y_pred==0)).sum())
    prec = TP/(TP+FP) if (TP+FP)>0 else 0.0
    rec  = TP/(TP+FN) if (TP+FN)>0 else 0.0
    f1   = (2*prec*rec)/(prec+rec) if (prec+rec)>0 else 0.0
    return pd.DataFrame([{
        "TP": TP, "FP": FP, "TN": TN, "FN": FN,
        "precision": round(prec,4),
        "recall": round(rec,4),
        "f1": round(f1,4),
        "num_claims": int(len(df))
    }])

def per_type_metrics(d: pd.DataFrame) -> pd.DataFrame:
    # Keep rows with a valid true label to split hallucinated vs factual
    df = d[d["true_is_factual"].isin([0,1])].copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "type","support","TP","FN","FP_restricted","precision_restricted","recall","f1",
            "avg_factuality_all","avg_factuality_TP"
        ])

    # FP_restricted pool: factual claims predicted as hallucination (shared across types)
    df_f = df[df["true_is_factual"]==1]
    FP_pool = int((df_f["pred_is_factual"]==0).sum())

    # Hallucinated truths; for TP/FN we need valid predictions
    df_h_all = df[df["true_is_factual"]==0].copy()
    df_h_pred = df[(df["true_is_factual"]==0) & (df["pred_is_factual"].isin([0,1]))].copy()

    df_h_all["claim_type"] = df_h_all["claim_type"].apply(norm_type)
    df_h_pred["claim_type"] = df_h_pred["claim_type"].apply(norm_type)

    # Unique chunk table for averaging factuality by chunk
    chunk_table = (df[["chunk_id","chunk_factuality_score"]]
                   .drop_duplicates(subset=["chunk_id"])
                   .set_index("chunk_id"))

    out = []
    for t in sorted([x for x in df_h_all["claim_type"].unique() if x in CANONICAL_TYPES]):
        # --- recall metrics (need valid predictions)
        dft_pred = df_h_pred[df_h_pred["claim_type"]==t]
        support = len(dft_pred)  # only those with a prediction
        TP = int((dft_pred["pred_is_factual"]==0).sum())
        FN = int((dft_pred["pred_is_factual"]==1).sum())
        recall = TP/(TP+FN) if (TP+FN)>0 else 0.0
        precision_r = TP/(TP+FP_pool) if (TP+FP_pool)>0 else (1.0 if TP>0 else 0.0)
        f1 = (2*precision_r*recall)/(precision_r+recall) if (precision_r+recall)>0 else 0.0

        # --- factuality context (use UNIQUE chunks)
        # all hallucinations of type t (TP+FN+pred-missing)
        dft_all = df_h_all[df_h_all["claim_type"]==t]
        chunk_ids_all = dft_all["chunk_id"].dropna().unique()
        avg_factuality_all = (float(chunk_table.loc[list(chunk_ids_all), "chunk_factuality_score"].mean())
                              if len(chunk_ids_all) else np.nan)

        # only TPs of type t
        chunk_ids_tp = dft_pred.loc[dft_pred["pred_is_factual"]==0, "chunk_id"].dropna().unique()
        avg_factuality_tp = (float(chunk_table.loc[list(chunk_ids_tp), "chunk_factuality_score"].mean())
                             if len(chunk_ids_tp) else np.nan)

        out.append({
            "type": t,
            "support": support,
            "TP": TP, "FN": FN,
            "FP_restricted": FP_pool,
            "precision_restricted": round(precision_r,4),
            "recall": round(recall,4),
            "f1": round(f1,4),
            "avg_factuality_all": round(avg_factuality_all,4) if pd.notna(avg_factuality_all) else np.nan,
            "avg_factuality_TP": round(avg_factuality_tp,4) if pd.notna(avg_factuality_tp) else np.nan,
        })

    # Sort primarily by recall (sensitivity), then by support
    return pd.DataFrame(out).sort_values(["recall","support"], ascending=[False,False]).reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    in_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", encoding="utf-8") as f:
        items = json.load(f)

    df = flatten(items)

    # FYI: how many rows will be ignored in overall metrics due to missing predictions
    skipped = len(df) - int((df["true_is_factual"].isin([0,1]) & df["pred_is_factual"].isin([0,1])).sum())
    if skipped > 0:
        print(f"Note: {skipped} rows have missing/invalid labels and are ignored for overall/TP/FN.")

    df.to_csv(outdir / "claims_flat.csv", index=False)

    overall = overall_metrics(df)
    overall.to_csv(outdir / "overall_metrics.csv", index=False)

    pertype = per_type_metrics(df)
    pertype.to_csv(outdir / "per_type_hallucination_metrics.csv", index=False)

    print("Overall metrics:")
    print(overall.to_string(index=False))
    print("\nPer-type metrics (higher recall = more sensitive):")
    if len(pertype):
        print(pertype.to_string(index=False))
        best = pertype.iloc[0]
        print(f"\nMost sensitive type: {best['type']} (recall={best['recall']}, support={best['support']})")
    else:
        print("(No hallucinated claims with valid predictions.)")

if __name__ == "__main__":
    main()
