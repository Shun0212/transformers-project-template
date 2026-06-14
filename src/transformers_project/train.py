import argparse
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from transformers_project.config import TrainConfig


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Fine-tune a Transformer text classifier.")
    parser.add_argument("--model-name", default=TrainConfig.model_name)
    parser.add_argument("--dataset-name", default=TrainConfig.dataset_name)
    parser.add_argument("--text-column", default=TrainConfig.text_column)
    parser.add_argument("--output-dir", type=Path, default=TrainConfig.output_dir)
    parser.add_argument("--max-length", type=int, default=TrainConfig.max_length)
    parser.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    parser.add_argument("--train-batch-size", type=int, default=TrainConfig.train_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=TrainConfig.eval_batch_size)
    parser.add_argument("--epochs", type=float, default=TrainConfig.epochs)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    return TrainConfig(**vars(parser.parse_args()))


def limit(dataset: Dataset, maximum: int | None) -> Dataset:
    return dataset if maximum is None else dataset.select(range(min(maximum, len(dataset))))


def accuracy_metrics(prediction) -> dict[str, float]:
    predictions = np.argmax(prediction.predictions, axis=-1)
    return {"accuracy": float((predictions == prediction.label_ids).mean())}


def main() -> None:
    config = parse_args()
    config.validate()
    set_seed(config.seed)

    dataset = load_dataset(config.dataset_name)
    eval_split = "validation" if "validation" in dataset else "test"
    train_dataset = limit(dataset["train"], config.max_train_samples)
    eval_dataset = limit(dataset[eval_split], config.max_eval_samples)
    num_labels = train_dataset.features["label"].num_classes
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def tokenize(batch):
        return tokenizer(batch[config.text_column], max_length=config.max_length, truncation=True)

    train_dataset = train_dataset.map(tokenize, batched=True)
    eval_dataset = eval_dataset.map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name, num_labels=num_labels
    )
    arguments = TrainingArguments(
        output_dir=str(config.output_dir),
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        num_train_epochs=config.epochs,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        seed=config.seed,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=accuracy_metrics,
    )
    trainer.train()
    trainer.save_model(config.output_dir / "final-model")
    tokenizer.save_pretrained(config.output_dir / "final-model")


if __name__ == "__main__":
    main()
