"""M4 demo：FastAPI 包住「检索 → 展开父节 → glm 作答」。

用法：python app/server.py   （默认 http://127.0.0.1:8000）
"""
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import run as rag  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

app = FastAPI(title="llm-infra-rag demo")

_state = {}


def _searcher():
    if "searcher" not in _state:
        cfg = rag.load_config()
        rerank = cfg.get("rerank") or "none"
        chunks = rag.load_chunks()
        _state["cfg"] = cfg
        _state["searcher"] = rag.Searcher(
            cfg["retriever"], chunks, None if rerank.lower() == "none" else rerank
        )
    return _state["searcher"], _state["cfg"]


def _llm():
    if "client" not in _state:
        rag.load_env_file()
        _state["client"], _state["model"] = rag.get_llm()
    return _state["client"], _state["model"]


class AskBody(BaseModel):
    question: str
    topk: Optional[int] = None


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/ask")
def ask(body: AskBody):
    question = body.question.strip()
    if not question:
        return {"error": "问题不能为空"}
    searcher, cfg = _searcher()
    topk = body.topk or int(cfg["topk"])
    client = model = llm_err = None
    try:
        client, model = _llm()
    except SystemExit as e:  # _llm 缺 API 配置时抛 SystemExit
        llm_err = str(e)
    t0 = time.perf_counter()
    search_q = question
    if client is not None and cfg.get("rewrite", "llm") == "llm":
        try:
            search_q = rag.make_search_query(question, client, model)
        except Exception:  # noqa: BLE001 改写失败退回原问题检索
            search_q = question
    retrieved, conf = searcher.search_with_conf(search_q, topk)
    t1 = time.perf_counter()
    res = {
        "sources": [
            {
                "id": c["id"],
                "title": c.get("title", ""),
                "snippet": c["text"][:220],
                "parent": c.get("parent"),
            }
            for c in retrieved
        ],
        "timings": {"retrieval_ms": round((t1 - t0) * 1000)},
    }
    if conf is not None:
        res["confidence"] = round(float(conf), 3)
    threshold = cfg.get("min_rerank_score")
    if threshold is not None and conf is not None and conf < threshold:
        res["answer"] = "不知道：资料库里没有找到足够相关的资料。"
        res["refused"] = True
    elif client is not None:
        try:
            res["answer"] = rag.call_llm(
                client, model, rag.SYSTEM_PROMPT, rag.build_prompt(question, retrieved)
            )
            res["model"] = model
        except Exception as e:  # noqa: BLE001
            res["answer"] = None
            res["error"] = f"生成失败：{type(e).__name__}: {e}"
    else:
        res["answer"] = None
        res["error"] = llm_err
    res["timings"]["generate_ms"] = round((time.perf_counter() - t1) * 1000)
    return res


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
