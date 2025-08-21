#!/usr/bin/env python3
import json, csv, re, argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, roc_curve
from bert_score import score as bert_score
import matplotlib.pyplot as plt


def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    s = text.lstrip()
    if not s:
        return []
    if s.startswith("["):
        data = json.loads(s)
        return data if isinstance(data, list) else [data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]

def split_turns(text: str) -> List[str]:
    parts = re.split(r"\n\s*\n", text)
    return [t.strip() for t in parts if t and t.strip()]

def read_transcript(transcripts_dir: Path, idx: int) -> List[str]:
    p = transcripts_dir / f"t{idx}.txt"
    if not p.exists():
        raise FileNotFoundError(f"Transcript not found: {p}")
    return split_turns(p.read_text(encoding="utf-8", errors="ignore"))

def retrieve_snippet_tfidf(claim: str, turns: List[str], topk: int = 6) -> str:
    docs = turns + [claim]
    vec = TfidfVectorizer(min_df=1).fit_transform(docs)
    claim_vec = vec[-1]
    turn_vecs = vec[:-1]
    sims = (turn_vecs @ claim_vec.T).toarray().ravel()
    idx = np.argsort(-sims)[:max(1, topk)]
    return "\n".join([turns[i] for i in idx])

def normalize_score01(x: float) -> float:
    if -1.0 <= x <= 1.0:
        return x if 0.0 <= x <= 1.0 else (x + 1.0) / 2.0
    return x

def compute_threshold_rows(y_true: List[int], scores: List[float]) -> List[Dict[str, float]]:
    thresholds = sorted(set(scores))
    n = len(y_true)
    rows = []
    for t in thresholds:
        y_pred = [1 if s >= t else 0 for s in scores]
        TP = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        FP = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        TN = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
        FN = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        precision = TP/(TP+FP) if (TP+FP)>0 else 0.0
        recall    = TP/(TP+FN) if (TP+FN)>0 else 0.0
        f1 = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
        acc = (TP+TN)/n if n>0 else 0.0
        rows.append({
            "threshold": float(t),
            "TP": int(TP), "FP": int(FP), "TN": int(TN), "FN": int(FN),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "accuracy": float(acc),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Predictions file (JSON or JSONL)")
    ap.add_argument("--transcripts-dir", required=True, help="Folder with t1.txt, t2.txt, ...")
    ap.add_argument("--outdir", default="../results/fenice_vs_bertscore_claimlevel_eval", help="Output folder")
    ap.add_argument("--fenice-score-key", default="claim_scores", help="Per-claim continuous Fenice scores key")
    ap.add_argument("--topk", type=int, default=6, help="TF-IDF top-k turns for fallback")
    ap.add_argument("--batch-size", type=int, default=64, help="BERTScore batch size")
    args = ap.parse_args()

    input_path = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_json_or_jsonl(input_path)
    print(f"Loaded {len(data)} items from {input_path}")

    turn_cache: Dict[int, List[str]] = {}
    y_for_fenice, fenice_scores01 = [], []
    cands, refs, y_for_bert = [], [], []
    missing_fenice = 0

    for ex in data:
        labels = ex.get("claim_true_labels", []) or []
        claims = ex.get("claims", []) or []
        aligns = ex.get("alignments", []) or []
        t_idx = int(ex.get("_transcript_index_used", 1))
        if t_idx not in turn_cache:
            turn_cache[t_idx] = read_transcript(Path(args.transcripts_dir), t_idx)
        turns = turn_cache[t_idx]

        fen_list = ex.get(args.fenice_score_key, [])
        for i, y in enumerate(labels):
            score_val: Optional[float] = None
            if isinstance(fen_list, list) and i < len(fen_list) and fen_list[i] is not None:
                try: score_val = float(fen_list[i])
                except: score_val = None
            if score_val is None and i < len(aligns):
                a = aligns[i] or {}
                if "score" in a and a["score"] is not None:
                    try: score_val = float(a["score"])
                    except: score_val = None

            if score_val is not None:
                y_for_fenice.append(int(y))
                fenice_scores01.append(normalize_score01(score_val))
            else:
                missing_fenice += 1

        for i, claim in enumerate(claims):
            ref = None
            if i < len(aligns):
                sp = (aligns[i] or {}).get("source_passage")
                if isinstance(sp, str) and sp.strip() and sp.strip().upper() != "DOCUMENT":
                    ref = sp.strip()
            if not ref:
                ref = retrieve_snippet_tfidf(claim, turns, topk=args.topk)
            cands.append(claim)
            refs.append(ref)
            if i < len(labels):
                y_for_bert.append(int(labels[i]))

    print(f"Fenice: {len(fenice_scores01)} claim scores; missing {missing_fenice}")
    print(f"BERTScore: {len(cands)} pairs...")

    bert_f1 = []
    for start in range(0, len(cands), args.batch_size):
        end = start + args.batch_size
        _, _, F1 = bert_score(cands[start:end], refs[start:end], lang="en", rescale_with_baseline=True)
        bert_f1.extend([float(x) for x in F1])

    csv_path = outdir / "fenice_vs_bertscore_thresholds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric","threshold","TP","FP","TN","FN","precision","recall","f1","accuracy"])
        writer.writeheader()
        for metric_name, y, scores in [("fenice", y_for_fenice, fenice_scores01), ("bertscore", y_for_bert, bert_f1)]:
            if len(set(y)) >= 2 and scores:
                for row in compute_threshold_rows(y, scores):
                    writer.writerow({"metric": metric_name, **row})
    print(f"Saved threshold table → {csv_path}")

    plot_path = outdir / "fenice_vs_bertscore_single_visual.png"
    auc_path  = outdir / "fenice_vs_bertscore_auc.json"
    aucs = {}

    plt.figure(figsize=(7,6))
    plt.plot([0,1],[0,1],"--", color="gray", label="Random")

    if len(set(y_for_fenice)) >= 2 and fenice_scores01:
        fpr_f, tpr_f, _ = roc_curve(y_for_fenice, fenice_scores01)
        auc_f = float(roc_auc_score(y_for_fenice, fenice_scores01))
        aucs["fenice_auc"] = auc_f
        plt.plot(fpr_f, tpr_f, label=f"FENICE (AUC={auc_f:.3f})")

    if len(set(y_for_bert)) >= 2 and bert_f1:
        fpr_b, tpr_b, _ = roc_curve(y_for_bert, bert_f1)
        auc_b = float(roc_auc_score(y_for_bert, bert_f1))
        aucs["bertscore_auc"] = auc_b
        plt.plot(fpr_b, tpr_b, label=f"BERTScore (AUC={auc_b:.3f})")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (Claim Level): FENICE vs BERTScore")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved visual → {plot_path}")

    auc_path.write_text(json.dumps(aucs, indent=2), encoding="utf-8")
    print(f"Saved AUCs → {auc_path}")
    print("Done")


if __name__ == "__main__":
    main()
