import os
import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# === Load API Key ===
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === Prompt templates ===
SYSTEM_PROMPT = (
    "You are a strict formatting assistant tasked with converting dialogue into continuous prose without paraphrasing.\n"
    "Instructions:\n"
    "- DO NOT paraphrase or modify the original dialogue.\n"
    "- Use reporting verbs (e.g., said, asked, replied) to connect utterances.\n"
    "- Keep all speaker names and exact words intact.\n"
    "- Remove special characters like \\n or \\ without altering the original wording.\n"
    "- Your goal is to stitch the dialogue into a natural, readable paragraph or two.\n"
)

USER_PROMPT_TEMPLATE = """
Task:
Convert the following list of speaker turns into a continuous narrative paragraph.

Instructions:
- Do NOT paraphrase any speech.
- Preserve the original text exactly.
- Use reporting verbs to connect turns (e.g., said, replied, continued).
- Avoid escape characters such as \\, \\n, or \\" — clean them entirely.
- Output should be clean, natural text without formatting symbols.

Input Dialogue:
{dialogue}

Output:
"""

# === Function to convert a list of turns into narrative ===
def convert_context_to_narrative(turns):
    joined_turns = "\n".join(turns)
    prompt = USER_PROMPT_TEMPLATE.format(dialogue=joined_turns)

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=1200
    )

    output_text = response.choices[0].message.content.strip()
     # Post-clean: remove unwanted characters
    cleaned_output = (
        output_text
        .replace('\\n', ' ')
        .replace('\n', ' ')
        .replace('\\', '')
        .replace('  ', ' ')
        .strip()
    )

    return cleaned_output

# === Batch processing all files ===
def process_contexts_to_narrative(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file in input_dir.glob("*.json"):
        print(f"Processing {file.name}")
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for entry in data:
            if isinstance(entry.get("context"), list):
                try:
                    narrative = convert_context_to_narrative(entry["context"])
                    entry["context_narrative"] = narrative
                except Exception as e:
                    print(f"Error in chunk {entry.get('chunk_id')}: {e}")
                    entry["context_narrative"] = "ERROR"

        # Save with modified filename
        output_file = output_dir / file.name.replace("_hallucinated_with_summary.json", "_with_narrative_context.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"Saved updated file: {output_file.name}")

# === Entry point ===
if __name__ == "__main__":
    process_contexts_to_narrative(
        input_dir=Path("../../data/generated_summaries/hallucinated_summaries"),
        output_dir=Path("../../data/generated_summaries/narrative_contexts")
    )
