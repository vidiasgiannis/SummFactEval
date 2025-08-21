import json
from pathlib import Path
from collections import defaultdict
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Prompts ===
SYSTEM_PROMPT = (
    "You are a summarization assistant. Your job is to generate short summaries using only provided answers. "
    "You must not add, infer, paraphrase, or include information that is not explicitly stated. Do not use external knowledge."
)

USER_PROMPT_TEMPLATE = """
Generate a short, precise summary based only on the answers below.

- Do not infer or assume anything not clearly stated.
- Do not rephrase content creatively.
- Focus only on combining what is explicitly written.

Answers:
{answers}

Summary:
"""

def generate_summary_from_answers(answers):
    joined_answers = "\n".join(f"- {a}" for a in answers)
    prompt = USER_PROMPT_TEMPLATE.format(answers=joined_answers)

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=800
    )
    return response.choices[0].message.content.strip()

def group_and_generate(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in input_dir.glob("*_chunks_gold.json"):
        print(f"Processing {input_file.name}...")

        with open(input_file, "r") as f:
            data = json.load(f)

        grouped = defaultdict(lambda: {"questions": [], "answers": [], "context": None})

        for entry in data:
            cid = entry["chunk_id"]
            grouped[cid]["questions"].append(entry["question"])
            grouped[cid]["answers"].append(entry["answer"])
            grouped[cid]["context"] = entry["context"]  # assumed same context for all entries in chunk

        output = []
        for chunk_id, group in grouped.items():
            try:
                summary = generate_summary_from_answers(group["answers"])
                output.append({
                    "chunk_id": chunk_id,
                    "context": group["context"],
                    "questions": group["questions"],
                    "answers": group["answers"],
                    "summary": summary
                })
                print(f"✅ Summary for chunk {chunk_id} done.")
            except Exception as e:
                print(f"Error processing chunk {chunk_id}: {e}")

        output_file = output_dir / input_file.with_name(input_file.stem + "_with_summary.json").name
        with open(output_file, "w") as f:
            json.dump(output, f, indent=2)

        print(f"Saved summaries to {output_file.name}\n")

if __name__ == "__main__":
    group_and_generate(
        input_dir=Path("../../data/generated_answers/silver"),
        output_dir=Path("../../data/generated_summaries/silver_summaries")
    )
