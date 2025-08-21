import json
import re
from pathlib import Path
from typing import List, Tuple, Dict, Union, Optional

import numpy as np
import pandas as pd


# ------------------------- I/O -------------------------

def load_json_array(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # tolerate a single object file
        return [data]
    raise ValueError(f"Unsupported JSON structure in {path}: {type(data)}")


def list_json_files(input_dir: Union[str, Path]) -> List[Path]:
    p = Path(input_dir)
    files = sorted(list(p.glob("*.json")))
    if not files:
        raise FileNotFoundError(f"No *.json files found under: {p.resolve()}")
    return files


# ------------------------- threshold parsing -------------------------

def parse_threshold_from_name(path: Path) -> Optional[float]:
    """
    Try to infer the threshold from a filename.
    Examples handled:
      predicted_..._0_10.json  -> 0.10
      predicted_..._0.25.json  -> 0.25
      chunks_with_..._t_0p90.json -> 0.90
      ..._t-0p85.json          -> 0.85
    """
    name = path.stem

    # Pattern A: "..._t_0p90" or "t-0p90"
    m = re.search(r"[tT][_-]?(\d+p\d+|\d+(?:\.\d+)?)", name)
    if m:
        token = m.group(1).replace("p", ".")
        try:
            return float(token)
        except ValueError:
            pass

    # Pattern B: suffix like "_0_10"
    m = re.search(r"_((?:\d+_)+\d+)$", name)
    if m:
        token = m.group(1).replace("_", ".")
        try:
            return float(token)
        except ValueError:
            pass

    # Pattern C: suffix like "_0.10"
    m = re.search(r"_(\d+(?:\.\d+)?)$", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    return None


# ------------------------- metrics helpers -------------------------

def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0

def per_chunk_metrics(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float]:
    y_true = np.asarray(y_true, int); y_pred = np.asarray(y_pred, int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    prec = _safe_div(tp, tp + fp)
    rec  = _safe_div(tp, tp + fn)
    f1   = _safe_div(2 * prec * rec, (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1

def global_confusion(pairs: List[Tuple[int,int]]) -> Dict[str, int]:
    if not pairs:
        return {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    y_true = np.asarray([t for t, _ in pairs], int)
    y_pred = np.asarray([p for _, p in pairs], int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}

def metrics_from_conf(conf: Dict[str,int]) -> Dict[str, float]:
    tp, fp, tn, fn = conf["TP"], conf["FP"], conf["TN"], conf["FN"]
    prec = _safe_div(tp, tp + fp)
    rec  = _safe_div(tp, tp + fn)
    f1   = _safe_div(2 * prec * rec, (prec + rec)) if (prec + rec) > 0 else 0.0
    acc  = _safe_div(tp + tn, tp + tn + fp + fn)
    return {
        "precision_micro": round(prec, 4),
        "recall_micro": round(rec, 4),
        "f1_micro": round(f1, 4),
        "accuracy": round(acc, 4),
    }


# ------------------------- evaluators -------------------------

def evaluate_claims(items: List[dict]) -> Tuple[Dict[str,int], Dict[str,float], Dict[str,float]]:
    """
    Returns:
      - global confusion dict (TP/FP/TN/FN)
      - micro metrics dict
      - macro-by-chunk metrics dict (precision_macro_chunk, recall_macro_chunk, f1_macro_chunk)
    """
    all_pairs: List[Tuple[int,int]] = []
    chunk_precisions, chunk_recalls, chunk_f1s = [], [], []

    for e in items:
        y_true = e.get("claim_true_labels", []) or []
        y_pred = e.get("claim_pred_labels", []) or []
        n = min(len(y_true), len(y_pred))
        if n == 0:
            continue
        y_true = [int(v) for v in y_true[:n]]
        y_pred = [int(v) for v in y_pred[:n]]

        all_pairs.extend(zip(y_true, y_pred))
        p, r, f = per_chunk_metrics(y_true, y_pred)
        chunk_precisions.append(p); chunk_recalls.append(r); chunk_f1s.append(f)

    conf = global_confusion(all_pairs)
    micro = metrics_from_conf(conf)
    macro = {
        "precision_macro_chunk": round(float(np.mean(chunk_precisions)) if chunk_precisions else 0.0, 4),
        "recall_macro_chunk": round(float(np.mean(chunk_recalls)) if chunk_recalls else 0.0, 4),
        "f1_macro_chunk": round(float(np.mean(chunk_f1s)) if chunk_f1s else 0.0, 4),
    }
    return conf, micro, macro


def evaluate_summaries(items: List[dict]) -> Tuple[Dict[str,int], Dict[str,float], bool]:
    """
    Summary-level: one global confusion + micro metrics.
    Returns (conf, micro, has_data).
    Requires ground-truth under one of: 'label', 'summary_true_label', 'summary_label'
    and predicted under 'summary_pred_label'.
    """
    pairs: List[Tuple[int,int]] = []
    for e in items:
        # true
        y_true = None
        for k in ["label", "summary_true_label", "summary_label"]:
            if k in e:
                try:
                    y_true = int(e[k]); break
                except (TypeError, ValueError):
                    pass
        if y_true is None:
            continue
        # pred
        if "summary_pred_label" not in e:
            continue
        try:
            y_pred = int(e["summary_pred_label"])
        except (TypeError, ValueError):
            continue
        pairs.append((y_true, y_pred))

    has_data = len(pairs) > 0
    conf = global_confusion(pairs) if has_data else {"TP":0,"FP":0,"TN":0,"FN":0}
    micro = metrics_from_conf(conf)
    return conf, micro, has_data


# ------------------------- driver -------------------------

def run(input_dir: Union[str, Path], out_dir: Union[str, Path], write_confusion_tables: bool = False):
    input_dir = Path(input_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    files = list_json_files(input_dir)
    claim_rows = []
    summary_rows = []
    pretty_conf_claim, pretty_conf_summary = [], []

    for f in files:
        items = load_json_array(f)
        thr = parse_threshold_from_name(f)
        thr_str = f"{thr:.4f}" if thr is not None else "UNKNOWN"

        # ---- claims ----
        c_conf, c_micro, c_macro = evaluate_claims(items)
        claim_rows.append({
            "file": f.name,
            "threshold": thr_str,
            **c_conf,
            **c_micro,
            **c_macro,
        })
        if write_confusion_tables:
            pretty_conf_claim.extend([
                {"file": f.name, "threshold": thr_str, "actual\\pred": "Positive(1)", "Pred=1": c_conf["TP"], "Pred=0": c_conf["FN"]},
                {"file": f.name, "threshold": thr_str, "actual\\pred": "Negative(0)", "Pred=1": c_conf["FP"], "Pred=0": c_conf["TN"]},
            ])

        # ---- summaries (if present) ----
        s_conf, s_micro, has_summ = evaluate_summaries(items)
        if has_summ:
            summary_rows.append({
                "file": f.name,
                "threshold": thr_str,
                **s_conf,
                **s_micro,
            })
            if write_confusion_tables:
                pretty_conf_summary.extend([
                    {"file": f.name, "threshold": thr_str, "actual\\pred": "Positive(1)", "Pred=1": s_conf["TP"], "Pred=0": s_conf["FN"]},
                    {"file": f.name, "threshold": thr_str, "actual\\pred": "Negative(0)", "Pred=1": s_conf["FP"], "Pred=0": s_conf["TN"]},
                ])

    # write CSVs
    if claim_rows:
        df_claim = pd.DataFrame(claim_rows)
        # sort by numeric threshold when available
        with np.errstate(all='ignore'):
            df_claim["_thr_num"] = pd.to_numeric(df_claim["threshold"], errors="coerce")
        df_claim = df_claim.sort_values(["_thr_num", "threshold"]).drop(columns=["_thr_num"])
        df_claim.to_csv(out_dir / "claims_metrics_by_threshold.csv", index=False)

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        with np.errstate(all='ignore'):
            df_summary["_thr_num"] = pd.to_numeric(df_summary["threshold"], errors="coerce")
        df_summary = df_summary.sort_values(["_thr_num", "threshold"]).drop(columns=["_thr_num"])
        df_summary.to_csv(out_dir / "summaries_metrics_by_threshold.csv", index=False)

    if write_confusion_tables and claim_rows:
        pd.DataFrame(pretty_conf_claim).to_csv(out_dir / "claims_confusion_tables_by_threshold.csv", index=False)
    if write_confusion_tables and summary_rows:
        pd.DataFrame(pretty_conf_summary).to_csv(out_dir / "summaries_confusion_tables_by_threshold.csv", index=False)

    print("✅ Done.")
    if claim_rows:
        print(f"- Claims metrics:    {out_dir / 'claims_metrics_by_threshold.csv'}")
        if write_confusion_tables:
            print(f"- Claims confusions: {out_dir / 'claims_confusion_tables_by_threshold.csv'}")
    if summary_rows:
        print(f"- Summaries metrics: {out_dir / 'summaries_metrics_by_threshold.csv'}")
        if write_confusion_tables:
            print(f"- Summaries conf.:   {out_dir / 'summaries_confusion_tables_by_threshold.csv'}")


if __name__ == "__main__":
    # ---- EDIT THESE PATHS ----
    run(
        input_dir=r"..\data\predicted_labels",   # folder with your per-threshold JSON files
        out_dir=r"..\results\threshold_eval",
        write_confusion_tables=True,                            # False if you only want the metric CSVs
    )
