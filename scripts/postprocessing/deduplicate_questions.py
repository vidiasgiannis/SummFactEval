
import json
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np

def load_all_questions(input_dir):
    input_dir = Path(input_dir)
    questions_data = []
    for file in input_dir.glob("*_questions.json"):
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)
            for entry in data:
                questions_data.append({
                    "chunk_id": entry["chunk_id"],
                    "questions": entry["questions"],
                    "turns": entry["turns"],
                    "file": file.name
                })
    return questions_data

def deduplicate_questions(questions_data, similarity_threshold=0.85):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    seen_embeddings = []
    seen_questions = []
    cleaned_data = []

    for entry in questions_data:
        unique_questions = []
        for question in entry["questions"]:
            embedding = model.encode([question])[0].reshape(1, -1)
            if seen_embeddings:
                similarities = cosine_similarity(embedding, np.vstack(seen_embeddings))
                if np.max(similarities) >= similarity_threshold:
                    continue
            seen_embeddings.append(embedding)
            seen_questions.append(question)
            unique_questions.append(question)

        if unique_questions:
            cleaned_data.append({
                "chunk_id": entry["chunk_id"],
                "turns": entry["turns"],
                "questions": unique_questions,
                "file": entry["file"]
            })

    return cleaned_data

def save_deduplicated_data(cleaned_data, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_map = {}
    for entry in cleaned_data:
        file_map.setdefault(entry["file"], []).append({
            "chunk_id": entry["chunk_id"],
            "turns": entry["turns"],
            "questions": entry["questions"]
        })

    for fname, content in file_map.items():
        with open(output_dir / fname, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    input_dir = Path("../../data/processed_qa_pairs")  # Adjust if needed
    output_dir = Path("../../data/unique_qa_pairs")

    questions_data = load_all_questions(input_dir)
    deduplicated_data = deduplicate_questions(questions_data)
    save_deduplicated_data(deduplicated_data, output_dir)
    print("Deduplicated questions saved.")
