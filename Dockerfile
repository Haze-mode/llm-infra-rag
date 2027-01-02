FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY eval/run.py eval/config.json eval/
COPY corpus/ corpus/

ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000

CMD ["python", "app/server.py"]
