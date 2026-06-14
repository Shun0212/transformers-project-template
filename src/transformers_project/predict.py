import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run text classification inference.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    inputs = tokenizer(args.text, return_tensors="pt", truncation=True)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
    label_id = int(probabilities.argmax())
    result = {
        "label": model.config.id2label.get(label_id, str(label_id)),
        "score": float(probabilities[label_id]),
    }
    print(result)


if __name__ == "__main__":
    main()
