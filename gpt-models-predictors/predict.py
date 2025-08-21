#!/usr/bin/env python3
"""
fenice_gpt4_transcripts.py

Uses the FULL transcript text as SOURCE TEXT for fact-checking claims.

Transcript assignment rule:
- Start with Transcript 1.
- As you iterate through the input examples, whenever you hit a new example
  where chunk_id == 0 *and it's not the first example*, you SWITCH to the next
  transcript (2, then 3, then 4).
- Filenames are assumed: t1.txt, t2.txt, t3.txt, t4.txt under --transcripts-dir.

Input format:
- JSONL (one JSON object per line) OR a single JSON array of objects.

Output:
- A JSONL where each line is the original object PLUS:
    - gpt4_claim_pred_labels: [0/1 per claim]
    - gpt4_summary_pred_label: 1 if all claims supported else 0

Usage (Windows/macOS/Linux, one line):
  python fenice_gpt4_transcripts.py ^
    --input ../data/hallucination_type/labeled_with_bert_ner.json ^
    --output ../data/hallucination_type/gpt4_predictions_full.json ^
    --transcripts-dir ../data/raw_dialogues ^
    --num-transcripts 4 ^
    --model gpt-4o-mini

Requirements:
  pip install openai==1.* python-dotenv
  .env file with: OPENAI_API_KEY=sk-xxxx
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

# --- .env for API key ---
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from openai import OpenAI


# ================= Helpers =================

def require_api_key():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not found. Put it in a .env file or your environment.\n"
            "Example .env:\n  OPENAI_API_KEY=sk-..."
        )

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def load_examples_auto(path: str) -> List[Dict[str, Any]]:
    """
    Loads either:
      - JSONL (one JSON object per line), or
      - a single JSON array of objects.
    Handles UTF-8 BOM and empty lines. Raises a helpful error with line numbers for JSONL.
    """
    with open(path, "r", encoding="utf-8-sig") as f:
        text = f.read()

    stripped = text.lstrip()
    if not stripped:
        return []

    if stripped.startswith("["):  # JSON array
        data = json.loads(stripped)
        if isinstance(data, dict):
            return [data]
        if not isinstance(data, list):
            raise ValueError("Top-level JSON must be a list or object.")
        return data

    # JSONL
    examples: List[Dict[str, Any]] = []
    for i, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            examples.append(json.loads(line))
        except json.JSONDecodeError as e:
            preview = line[:120].replace("\t", "\\t")
            raise ValueError(f"Invalid JSON on line {i}: {e.msg}. Line starts with: {preview!r}") from e
    return examples

def build_output_path(input_path: str) -> str:
    """Default output path next to input, suffix _gpt4_predictions.json"""
    folder = os.path.dirname(os.path.abspath(input_path))
    stem = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(folder, f"{stem}_gpt4_predictions.json")

def read_transcript(transcripts_dir: Path, index: int) -> str:
    """Read transcript text from t{index}.txt in transcripts_dir."""
    path = transcripts_dir / f"t{index}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")
    return path.read_text(encoding="utf-8")

SYSTEM_PROMPT = (
    "You are a careful fact checker. Given SOURCE TEXT and a list of CLAIMS, "
    "decide for each claim whether it is SUPPORTED by the SOURCE TEXT.\n\n"
    "Rules:\n"
    "1) Output strict JSON only, with keys: labels (array of 0 or 1; 1=SUPPORTED, 0=UNSUPPORTED).\n"
    "2) Judge only by the provided SOURCE TEXT. If the source does not clearly support a claim, mark 0.\n"
    "3) Keep the claim order exactly the same as given.\n"
)

USER_PROMPT_TEMPLATE = """SOURCE TEXT (full transcript):
{source_text}

CLAIMS (in order):
{claims_json}

Return JSON only:
{{
  "labels": [ ... ]   // 1 per claim; 1 = supported, 0 = unsupported
}}
"""

def call_model(client: OpenAI, model: str, source_text: str, claims: List[str], max_retries: int = 5) -> List[int]:
    """Send full transcript + claims to the model, return [0/1] labels."""
    user_msg = USER_PROMPT_TEMPLATE.format(
        source_text=source_text,
        claims_json=json.dumps(claims, ensure_ascii=False, indent=2)
    )

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            labels = data.get("labels", [])
            if not isinstance(labels, list) or len(labels) != len(claims):
                raise ValueError("Model returned invalid labels length.")
            return [1 if int(x) == 1 else 0 for x in labels]
        except Exception:
            time.sleep(2 ** attempt)

    # Fallback if all retries fail
    return [0] * len(claims)


# ================= Main =================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input JSONL or JSON array")
    parser.add_argument("--output", help="Path to output JSONL (defaults next to input with _gpt4_predictions.json)")
    parser.add_argument("--transcripts-dir", default="../data/raw_dialogues",
                        help="Directory containing t1.txt ... tN.txt (default: ../data/raw_dialogues)")
    parser.add_argument("--num-transcripts", type=int, default=4,
                        help="Number of transcripts available (default: 4)")
    parser.add_argument("--model", default="gpt-4o-mini",
                        help="OpenAI model name (e.g., gpt-4o, gpt-4.1, gpt-4o-mini)")
    args = parser.parse_args()

    require_api_key()
    client = OpenAI()

    # Load and validate examples
    examples = load_examples_auto(args.input)
    total = len(examples)
    if total == 0:
        print("No examples found in input.")
        return

    # Output path
    out_path = args.output or build_output_path(args.input)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Load Transcript 1 initially
    transcripts_dir = Path(args.transcripts_dir)
    current_transcript_index = 1
    current_transcript_text = read_transcript(transcripts_dir, current_transcript_index)

    processed = 0
    started_at = utc_now_iso()

    with open(out_path, "w", encoding="utf-8") as out_f:
        for idx, ex in enumerate(examples):
            # Switch transcript *before processing* this example IF:
            # - this is NOT the very first example, and
            # - the current example has chunk_id == 0
            # This makes the chunk with id==0 the FIRST item of the NEW transcript.
            try:
                chunk_id = ex.get("chunk_id")
            except AttributeError:
                chunk_id = None

            if idx > 0 and chunk_id == 0:
                # advance transcript
                if current_transcript_index < args.num_transcripts:
                    current_transcript_index += 1
                    current_transcript_text = read_transcript(transcripts_dir, current_transcript_index)
                else:
                    # If we exceed provided transcripts, keep using the last one (or raise)
                    raise IndexError(
                        f"Encountered a new chunk boundary (chunk_id == 0) at item {idx}, "
                        f"but num-transcripts={args.num_transcripts} was already exhausted."
                    )

            claims = ex.get("claims", [])
            if not isinstance(claims, list) or not claims:
                # Skip records without claims
                continue

            # Use FULL transcript text as source
            labels = call_model(client, args.model, current_transcript_text, claims)
            summary_pred_label = 1 if all(l == 1 for l in labels) else 0

            # Augment and write
            ex["gpt4_claim_pred_labels"] = labels
            ex["gpt4_summary_pred_label"] = summary_pred_label
            ex["_transcript_index_used"] = current_transcript_index  # helpful for debugging

            out_f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            processed += 1

            # Progress
            pct = (processed / total) * 100
            print(f"[{processed}/{total}] {pct:.2f}% complete", end="\r", flush=True)

    print(f"\nDone. Processed {processed}/{total} examples.")
    print(f"Output saved to: {out_path}")
    print(f"Started at: {started_at}, Finished at: {utc_now_iso()}")

if __name__ == "__main__":
    main()
