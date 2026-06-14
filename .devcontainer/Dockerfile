# CUDA 12.8 + cuDNN8 ベース（Ubuntu 22.04）
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

# 作業ディレクトリ
WORKDIR /app

# Python3, pip, git, MPI（OpenMPI）をインストール
RUN apt-get update && \
    apt-get install -y python3 python3-pip git openmpi-bin libopenmpi-dev curl

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# pip management tools
RUN pip3 install --upgrade pip packaging