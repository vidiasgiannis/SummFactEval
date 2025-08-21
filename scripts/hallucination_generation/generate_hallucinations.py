import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load environment variables and initialize OpenAI client
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Prompt templates
SYSTEM_PROMPT = (
    "You are a summarization corruption assistant tasked with introducing subtle, realistic factual errors "
    "into short financial conversation summaries for the purpose of testing hallucination detection models.\n"
    "Rules:\n"
    "- Introduce 1–2 factual inaccuracies per summary.\n"
    "- Modify amounts, dates, or financial goals ONLY (not names).\n"
    "- Maintain grammatical and semantic coherence.\n"
    "- Use [brackets] to clearly mark hallucinated content.\n"
    "- Do NOT add external or invented facts.\n"
    "- Keep it subtle and realistic."
)

USER_PROMPT_TEMPLATE = """
Original summary:
"{summary}"

Modified version with subtle hallucinations (use [brackets] to mark changes):
"""

def generate_hallucinated_summary(original_summary: str) -> str:
    user_prompt = USER_PROMPT_TEMPLATE.format(summary=original_summary.strip())

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3,
        max_tokens=800
    )
    return response.choices[0].message.content.strip()

def process_files_with_gold_summaries(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file in input_dir.glob("*_with_summary.json"):
        print(f"Processing {file.name}")
        with open(file, "r") as f:
            data = json.load(f)

        for entry in data:
            try:
                original_summary = entry["summary"]
                hallucinated = generate_hallucinated_summary(original_summary)
                entry["hallucinated_summary"] = hallucinated
                print(f"Chunk {entry['chunk_id']} hallucinated.")
            except Exception as e:
                print(f"Error on chunk {entry['chunk_id']}: {e}")
                entry["hallucinated_summary"] = "ERROR"

        # Replace "gold" with "hallucinated" in filename
        new_name = file.name.replace("gold_with_summary", "hallucinated_with_summary")
        output_file = output_dir / new_name
        with open(output_file, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Saved to: {output_file.name}\n")

if __name__ == "__main__":
    process_files_with_gold_summaries(
        input_dir=Path("../../data/generated_summaries/silver_summaries"),
        output_dir=Path("../../data/generated_summaries/hallucinated_summaries")
    )
