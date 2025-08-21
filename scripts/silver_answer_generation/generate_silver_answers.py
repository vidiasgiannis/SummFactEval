
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Prompts
SYSTEM_PROMPT = (
    "You are a helpful financial assistant. Your task is to answer user questions "
    "based strictly on the conversation provided. Do not add any external information or assumptions. "
    "Only use the text provided to answer factually."
)

USER_PROMPT_TEMPLATE = """
Given the following conversation and a related factual question, provide a precise answer using only the information from the conversation.

Conversation:
{turns}

Question:
{question}

Answer:
"""

def generate_answer(chunk_turns, question):
    turns_text = "\n".join(chunk_turns).strip()
    prompt = USER_PROMPT_TEMPLATE.format(turns=turns_text, question=question.strip())

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=150
    )

    return response.choices[0].message.content.strip()

def process_qa_files(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in input_dir.glob("*_questions.json"):
        print(f"Processing {input_file.name}...", flush=True)
        with open(input_file, "r", encoding="utf-8") as f:
            qa_data = json.load(f)

        answers_data = []
        for entry in qa_data:
            questions = entry["questions"]
            if isinstance(questions, str):
                questions = [q.strip() for q in questions.strip().split("\n") if q.strip()]

            for j, question in enumerate(questions):
                try:
                    print(f"→ Generating answer for chunk {entry['chunk_id']}, question {j+1}/{len(questions)}", flush=True)
                    answer = generate_answer(entry["turns"], question)
                    answers_data.append({
                        "chunk_id": entry["chunk_id"],
                        "question": question,
                        "answer": answer,
                        "context": entry["turns"]
                    })
                    time.sleep(1)  # avoid rate limits
                except Exception as e:
                    print(f"Error on chunk {entry['chunk_id']}, question: {question}\n{e}", flush=True)

        output_file = output_dir / input_file.name.replace("_questions.json", "_gold.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(answers_data, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(answers_data)} gold answers to {output_file.name}", flush=True)

if __name__ == "__main__":
    process_qa_files(
        input_dir="../../data/unique_qa_pairs",
        output_dir="../../data/generated_answers/gold_qa_pairs"
    )
