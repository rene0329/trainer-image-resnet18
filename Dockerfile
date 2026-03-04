# ──────────────────────────────────────────────
#  ResNet18 图像分类训练镜像 (CPU-only)
# ──────────────────────────────────────────────
FROM python:3.10-slim

LABEL maintainer="practice-server"
LABEL description="ResNet18 cat/dog image classification (CPU, transfer learning)"

WORKDIR /app

# 安装系统依赖（Pillow 编译依赖）
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
        libjpeg-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖（torch + torchvision CPU wheel）
COPY app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# 拷贝训练脚本
COPY app/train.py /app/train.py

ENTRYPOINT ["python", "/app/train.py"]
