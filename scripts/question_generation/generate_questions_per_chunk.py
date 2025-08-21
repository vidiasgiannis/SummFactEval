
import json
from pathlib import Path
from dotenv import load_dotenv
import os
from openai import OpenAI

# Load the OpenAI API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# System and user prompts
SYSTEM_PROMPT = (
    "You are a financial assistant expert in understanding and summarizing financial advisory dialogues. "
    "You generate high-quality, fact-based, non-redundant questions from these conversations."
)

USER_PROMPT_TEMPLATE = """
Given the following conversation excerpt, generate 3–5 precise, fact-based questions that could be answered using only the information in the text.

The questions should:
- Be relevant to the client's financial profile, goals, or assets.
- Avoid generic or open-ended language.
- Focus on extractable factual content.
- Do not repeat questions like 'What is the name of the client?' or similar generic forms.
- Avoid asking the same question using different wording.
- Prioritize unique, chunk-specific questions that have not been asked before.

---

Conversation:
{context_text}

---

Output only the list of questions, each on a new line:
"""

# Generate questions using GPT-4
def generate_questions_with_gpt4(turns: list[str]) -> list[str]:
    context_text = "\n".join(turns)
    prompt = USER_PROMPT_TEMPLATE.replace("{context_text}", context_text)

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        top_p=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        max_tokens=300
    )

    raw_output = response.choices[0].message.content.strip()
    questions = [q.strip("-•1234567890. ") for q in raw_output.splitlines() if q.strip()]
    return questions

# Load chunks from file
def load_chunks_from_json(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

# Process all JSON files with *_chunks.json
def process_all_chunks(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in input_dir.glob("*_chunks.json"):
        print(f"📄 Processing {input_file.name}...")
        chunks = load_chunks_from_json(input_file)
        processed = []

        for chunk in chunks:
            try:
                questions = generate_questions_with_gpt4(chunk["turns"])
                processed.append({
                    "chunk_id": chunk["chunk_id"],
                    "turns": chunk["turns"],
                    "questions": questions
                })
            except Exception as e:
                print(f"Error on chunk {chunk['chunk_id']} in {input_file.name}: {e}")

        output_file = output_dir / f"{input_file.stem}_questions.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(processed, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(processed)} chunks with questions to {output_file.name}")

if __name__ == "__main__":
    process_all_chunks(
        input_dir="../../data/processed_chunks",
        output_dir="../../data/processed_qa_pairs"
    )
