import json
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load API key from .env
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# System prompt for summarization
SYSTEM_PROMPT = (
    "You are a helpful assistant that writes clear and factual summaries of financial or advisory conversations.\n"
    "Summarize the full conversation transcript while preserving key factual details.\n"
    "Do not hallucinate or fabricate information. Keep the summary concise but complete."
)

# User prompt template
USER_PROMPT_TEMPLATE = """
Conversation Transcript:
{transcript}

Summary:
"""

# Function to generate a global summary
def generate_global_summary(full_text: str) -> str:
    user_prompt = USER_PROMPT_TEMPLATE.format(transcript=full_text.strip())
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0,
        max_tokens=800
    )
    return response.choices[0].message.content.strip()

def generate_global_summaries(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file in input_dir.glob("t*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            transcript = f.read()

        try:
            summary = generate_global_summary(transcript)
            result = {
                "source_passage": transcript,
                "summary": summary
            }

            output_path = output_dir / f"{file.stem}_global_summary.json"
            with open(output_path, "w", encoding="utf-8") as out_f:
                json.dump(result, out_f, indent=2, ensure_ascii=False)
            print(f"Saved: {output_path.name}")
        except Exception as e:
            print(f"Error processing {file.name}: {e}")

# Run the script
generate_global_summaries(
    input_dir="../../data/raw_dialogues",
    output_dir="../../data/generated_summaries/silver_global_summaries"
)