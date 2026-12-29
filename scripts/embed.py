"""给 corpus/chunks.jsonl 里的每个 chunk 算向量，输出 corpus/embeddings.npy。

用法：
    python scripts/embed.py
    python scripts/embed.py --model paraphrase-multilingual-MiniLM-L12-v2

默认模型 intfloat/multilingual-e5-base：多语言检索模型，512 token；
E5 系列要求文档侧加 "passage: " 前缀（查询侧对应 "query: "，在 run.py 里加）。
首次运行会从 hf-mirror.com 下载模型（约 1.1GB）。
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = ROOT / "corpus" / "chunks.jsonl"
EMBEDDINGS_PATH = ROOT / "corpus" / "embeddings.npy"
META_PATH = ROOT / "corpus" / "embeddings_meta.json"
DEFAULT_MODEL = "intfloat/multilingual-e5-base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    if not CHUNKS_PATH.exists():
        raise SystemExit("找不到 corpus/chunks.jsonl，先运行 python scripts/chunk.py")

    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks = []
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    if "e5" in args.model.lower():
        texts = [f"passage: {t}" for t in texts]

    print(f"模型：{args.model}；chunk：{len(chunks)} 个")
    t0 = time.time()
    model = SentenceTransformer(args.model)
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")
    np.save(EMBEDDINGS_PATH, emb)
    META_PATH.write_text(
        json.dumps(
            {
                "model": args.model,
                "dim": int(emb.shape[1]),
                "count": int(emb.shape[0]),
                "created": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"完成：{EMBEDDINGS_PATH}（{emb.shape[0]} x {emb.shape[1]}），耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
