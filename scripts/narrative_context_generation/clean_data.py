import os
import json
from pathlib import Path

def clean_text(text):
    if not isinstance(text, str):
        return text
    return (
        text.replace("\\n", " ")
            .replace("\\", "")
            .replace("\"", "")
            .replace("\n", " ")
            .replace("[", "")
            .replace("]", "")
            .strip()
    )

def clean_json_fields(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for file_path in input_dir.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for entry in data:
            for field in ["context_narrative", "summary", "hallucinated_summary"]:
                if field in entry:
                    entry[field] = clean_text(entry[field])

        output_file = output_dir / file_path.name
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    return f"Cleaned files have been saved to: {output_dir}"

# Run the cleaning process
input_folder = "../../data/generated_summaries/narrative_contexts"
output_folder = "../../data/generated_summaries/cleaned_data"
clean_json_fields(input_folder, output_folder)
