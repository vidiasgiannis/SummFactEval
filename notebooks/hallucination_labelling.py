from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import json
import re

# 1. Load NER model trained on OntoNotes (supports DATE, TIME, CARDINAL, etc.)
tokenizer = AutoTokenizer.from_pretrained("djagatiya/ner-bert-base-cased-ontonotesv5-englishv4")
model = AutoModelForTokenClassification.from_pretrained("djagatiya/ner-bert-base-cased-ontonotesv5-englishv4")
ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# 2. Temporal keywords to detect temporal concepts not caught by NER
TEMPORAL_KEYWORDS = [
    "short-term", "short term", "medium term", "long-term", "long term",
    "eventually", "soon", "in the future", "in the near future",
    "in the coming", "over time", "future outlook", "next year", "next quarter",
    "later", "after a while", "soon after", "before long"
]

# 3. Extract all text inside square brackets in a summary (hallucinated spans)
def extract_bracketed_text(summary):
    return re.findall(r'\[([^\[\]]+)\]', summary)

# 4. Classify a hallucinated span into one of 5 categories
def guess_type_with_ner(span, full_summary):
    context = full_summary.replace(f"[{span}]", span)
    entities = ner_pipeline(context)
    span_clean = span.strip().lower()

    matched_entity = None

    for ent in entities:
        ent_text = context[ent["start"]:ent["end"]].strip().lower()
        if span_clean in ent_text or ent_text in span_clean:
            matched_entity = ent
            break

    if matched_entity:
        label = matched_entity["entity_group"]
        print(f"Matched: '{span}' ➝ '{matched_entity['word']}' ({label})")

        # Custom mapping:
        if label in ["DATE", "TIME", "ORDINAL"]:
            return "date"
        elif label in ["CARDINAL", "QUANTITY", "MONEY", "PERCENT"]:
            return "number"
        elif label in ["PERSON"] and re.search(r"\d{4}", span_clean):
            # Heuristic: Person-labeled dates like "July 10, 1986"
            return "date"
        else:
            return "abstract"
    else:
        # Fallback: temporal keyword heuristic
        if any(k in span_clean for k in TEMPORAL_KEYWORDS):
            print(f"Heuristic match: '{span}' ➝ temporal")
            return "temporal"

        return "abstract"


# 5. Annotate hallucinated expressions in a single item
def annotate_item_with_bert(item):
    summary = item.get("hallucinated_summary", "")
    claims = item.get("claims", [])
    halluc_spans = extract_bracketed_text(summary)
    expressions = []
    claim_type_labels = ["factual"] * len(claims)

    for span in halluc_spans:
        span_type = guess_type_with_ner(span, summary)
        claim_idx = next((i for i, c in enumerate(claims) if span.lower() in c.lower()), None)
        matched_claim = claims[claim_idx] if claim_idx is not None else "UNMATCHED"

        expressions.append({
            "text": span,
            "matched_claim": matched_claim,
            "type": span_type
        })

        if claim_idx is not None:
            claim_type_labels[claim_idx] = span_type

    item["hallucinated_expressions"] = expressions
    item["claim_type_labels"] = claim_type_labels
    return item

# 6. Load your input file (replace with your real path if needed)
try:
    with open("updated_destination.json", "r", encoding="utf-8") as f:
        data = json.load(f)
except FileNotFoundError:
    print("File 'updated_destination.json' not found. Please make sure it exists.")
    exit(1)

# 7. Annotate each item in the dataset
for item in data:
    annotate_item_with_bert(item)

# 8. Save the labeled result safely

with open("labeled_with_bert_ner.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
print("File saved successfully as 'labeled_with_bert_ner.json'")
