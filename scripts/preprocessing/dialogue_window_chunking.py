import json
from pathlib import Path

def split_by_turns(text):
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    turns = []
    for i, line in enumerate(lines):
        if ":" in line:
            speaker, content = line.split(":", 1)
            turns.append(f"{speaker.strip()}: {content.strip()}")
        else:
            if turns:
                turns[-1] += " " + line.strip()
    return turns

def sliding_window_chunking(turns, window_size=6, stride=3):
    chunks = []
    chunk_id = 0
    for i in range(0, len(turns), stride):
        window = turns[i:i + window_size]
        if not window:
            continue
        chunks.append({
            "chunk_id": chunk_id,
            "turns": window,
            "context": "\n".join(window),
            "num_turns": len(window)
        })
        chunk_id += 1
        if i + window_size >= len(turns):
            break

    # Always include last partial chunk if missing
    if chunks and chunks[-1]["turns"][-1] != turns[-1]:
        final_chunk = turns[-window_size:]
        chunks.append({
            "chunk_id": chunk_id,
            "turns": final_chunk,
            "context": "\n".join(final_chunk),
            "num_turns": len(final_chunk)
        })

    return chunks

def process_all_transcripts(input_dir, output_dir, window_size=6, stride=3):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file in sorted(input_dir.glob("*.txt")):
        print(f"Processing {file.name}...")
        text = file.read_text(encoding="utf-8")
        turns = split_by_turns(text)
        chunks = sliding_window_chunking(turns, window_size, stride)
        out_file = output_dir / f"{file.stem}_chunks.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(chunks)} chunks to {out_file.name}")

if __name__ == "__main__":
    process_all_transcripts(
        input_dir='../../data/raw_dialogues',
        output_dir='../../data/processed_chunks',
        window_size=6,
        stride=3
    )
