FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# 默认走 SJTU 国内镜像：pip 只走 HTTP/1.1，阿里云对 HTTP/1.1 限速到 ~100KB/s，SJTU 不限速
# torch 从 PyTorch CPU 源装，避免默认 CUDA wheel（体积大且用不到 GPU）
ARG PIP_INDEX_URL=https://mirror.sjtu.edu.cn/pypi/web/simple
ARG TORCH_CPU_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -i "$PIP_INDEX_URL" --extra-index-url "$TORCH_CPU_INDEX_URL" "torch==2.16.0+cpu" \
    && pip install --no-cache-dir -i "$PIP_INDEX_URL" -r requirements.txt

COPY app/ app/
COPY eval/run.py eval/config.json eval/
COPY corpus/ corpus/

ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000

CMD ["python", "app/server.py"]
