from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    model_name: str = "distilbert-base-uncased"
    dataset_name: str = "imdb"
    text_column: str = "text"
    output_dir: Path = Path("outputs")
    max_length: int = 256
    learning_rate: float = 2e-5
    train_batch_size: int = 8
    eval_batch_size: int = 16
    epochs: float = 3.0
    seed: int = 42
    max_train_samples: int | None = None
    max_eval_samples: int | None = None

    def validate(self) -> None:
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if min(self.train_batch_size, self.eval_batch_size) <= 0:
            raise ValueError("batch sizes must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
