# Transformers Project Template

Hugging Face Transformers の学習・推論プロジェクトを始めるためのテンプレートです。
`uv`、CUDA 対応 Dev Container、`Trainer`、Ruff、pytest、GitHub Actions を含みます。

## Dev Container

VS Code でリポジトリを開き、**Dev Containers: Reopen in Container** を実行します。
NVIDIA Container Toolkit が必要です。

## Local Setup

```bash
uv sync
uv run pytest
```

## Train

既定では IMDb を DistilBERT で学習します。

```bash
uv run train --max-train-samples 1000 --max-eval-samples 500
```

## Predict

```bash
uv run predict --model-path outputs/final-model --text "This movie was great."
```

`src/transformers_project/train.py` のデータセット読み込みと前処理を変更して利用してください。
