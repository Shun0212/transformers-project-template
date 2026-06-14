import pytest

from transformers_project.config import TrainConfig


def test_default_config_is_valid() -> None:
    TrainConfig().validate()


def test_invalid_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch sizes"):
        TrainConfig(train_batch_size=0).validate()
