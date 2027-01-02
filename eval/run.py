"""一键评测：检索（BM25 / 向量 / RRF 混合）+ rerank + 原样 prompt 生成 + 打分 + 历史对比。

默认配置放在 eval/config.json（当前 M2：retriever=hybrid, rerank=BAAI/bge-reranker-v2-m3, topk=3），
优先级：命令行参数 > eval/config.json > 代码里的 DEFAULT_CONFIG。
检索结果缓存在 eval/retrieval_cache.json：同一配置 + 同一问题只算一次，首次慢、之后秒出；
删掉该文件（或首次计算时 Ctrl+C）可强制重算。

常用命令：
    # 1) 找某关键词对应的 chunk id（用来填 questions.json 的 gold_chunk_ids）
    python eval/run.py --search "PagedAttention"
    python eval/run.py --retriever bm25 --rerank none --search "前缀缓存"

    # 2) 默认 M2 检索评测（Hit@3 = 0.6750）
    python eval/run.py

    # 3) 只跑 BM25 基线
    python eval/run.py --retriever bm25 --rerank none --name m0-bm25-baseline

    # 4) 跑完整基线：BM25 + 原样 prompt 生成 + 字符 F1 打分（需要 OpenAI 兼容 API）
    set OPENAI_API_KEY=...
    set OPENAI_BASE_URL=https://.../v1
    set MODEL_NAME=...
    python eval/run.py --answer api --name m0-bm25-baseline
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # 管道/重定向时 GBK 控制台遇到特殊字符不崩
CHUNKS_PATH = ROOT / "corpus" / "chunks.jsonl"
PARENTS_PATH = ROOT / "corpus" / "parents.jsonl"
QUESTIONS_PATH = ROOT / "eval" / "questions.json"
HISTORY_PATH = ROOT / "eval" / "history.jsonl"
RETRIEVAL_CACHE_PATH = ROOT / "eval" / "retrieval_cache.json"

ABSTAIN_WORDS = ("不知道", "未提及", "没有提到", "无法回答", "无法确定", "没有提及", "不清楚")

SYSTEM_PROMPT = (
    "你是一个严谨的技术问答助手。只能根据下面提供的资料回答问题，用中文作答。"
    "如果资料里找不到答案，直接回答「不知道」，不要编造。"
    "回答要简洁：直接给结论和关键要点，控制在两三句话以内，不要复述资料原文或展开无关细节。"
)


# ---------- 基础 IO ----------

CONFIG_PATH = ROOT / "eval" / "config.json"
DEFAULT_CONFIG = {
    "retriever": "hybrid",
    "rerank": "BAAI/bge-reranker-v2-m3",
    "topk": 3,
    "rewrite": "llm",
    "min_rerank_score": None,
    "grounding_refuse": False,
    "answer": "none",
    "judge": "none",
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            user = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"eval/config.json 不是合法 JSON：{e}")
        if not isinstance(user, dict):
            raise SystemExit("eval/config.json 应该是一个 JSON 对象")
        cfg.update({k: v for k, v in user.items() if k in DEFAULT_CONFIG})
    for key, allowed in (
        ("retriever", ("bm25", "vector", "hybrid")),
        ("rewrite", ("none", "llm")),
        ("answer", ("none", "api")),
        ("judge", ("none", "api")),
    ):
        if cfg[key] not in allowed:
            raise SystemExit(f"eval/config.json 里 {key}={cfg[key]!r} 不合法，可选：{', '.join(allowed)}")
    if cfg["min_rerank_score"] is not None and not isinstance(cfg["min_rerank_score"], (int, float)):
        raise SystemExit("eval/config.json 里 min_rerank_score 应为数字或 null")
    if not isinstance(cfg["grounding_refuse"], bool):
        raise SystemExit("eval/config.json 里 grounding_refuse 应为 true 或 false")
    return cfg


def load_chunks():
    if not CHUNKS_PATH.exists():
        raise SystemExit("找不到 corpus/chunks.jsonl，先运行 python scripts/chunk.py")
    chunks = []
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_questions():
    if not QUESTIONS_PATH.exists():
        raise SystemExit("找不到 eval/questions.json")
    with QUESTIONS_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["questions"] if isinstance(data, dict) else data


# ---------- 检索：BM25 基线 ----------

CN_STOP = set("的 了 是 在 有 和 不 都 一 也 很 到 要 去 你 会 着 来 用 把 被 对 为 从 等 什么 哪些 怎么 分别".split())


def tokenize(text: str):
    import jieba
    jieba.setLogLevel(60)
    out = []
    for w in jieba.cut(text):
        w = w.lower()
        if not re.search(r"[0-9A-Za-z一-鿿]", w) or w in CN_STOP:
            continue
        if len(w) == 1 and re.match(r"[一-鿿]", w):
            continue
        out.append(w)
    return out


def build_bm25(chunks):
    from rank_bm25 import BM25Okapi
    corpus = [tokenize(c["title"] + "\n" + c["text"]) for c in chunks]
    return BM25Okapi(corpus)


def bm25_rank(bm25, query: str, topn: int):
    scores = bm25.get_scores(tokenize(query))
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:topn]


# ---------- 检索：向量 + RRF 混合 ----------

DEFAULT_EMBED_MODEL = "intfloat/multilingual-e5-base"
EMBEDDINGS_PATH = ROOT / "corpus" / "embeddings.npy"
EMBEDDINGS_META_PATH = ROOT / "corpus" / "embeddings_meta.json"
RRF_K = 60


def load_vector_store(chunks):
    import numpy as np
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from sentence_transformers import SentenceTransformer

    if not EMBEDDINGS_PATH.exists():
        raise SystemExit("找不到 corpus/embeddings.npy，先运行 python scripts/embed.py")
    meta = {}
    if EMBEDDINGS_META_PATH.exists():
        meta = json.loads(EMBEDDINGS_META_PATH.read_text(encoding="utf-8"))
    emb = np.load(EMBEDDINGS_PATH)
    if emb.shape[0] != len(chunks):
        raise SystemExit(
            f"向量数({emb.shape[0]})和 chunk 数({len(chunks)})不一致，重新运行 python scripts/embed.py"
        )
    model_name = meta.get("model", DEFAULT_EMBED_MODEL)
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:  # 本地没有缓存才联网下载
        model = SentenceTransformer(model_name)
    return model, emb, model_name


def vector_rank(model, emb, query: str, topn: int, prefix: str = ""):
    import numpy as np
    q = model.encode([prefix + query], normalize_embeddings=True)[0]
    return [int(i) for i in np.argsort(-(emb @ q))[:topn]]


def rrf_fuse(rankings, topk: int, k: int = RRF_K):
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: scores[i], reverse=True)[:topk]


def load_reranker(model_name: str):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(model_name, max_length=512, local_files_only=True)
    except Exception:  # 本地没有缓存才联网下载
        return CrossEncoder(model_name, max_length=512)


class Retriever:
    RERANK_POOL = 50

    def __init__(self, name: str, chunks, rerank_model: Optional[str] = None):
        self.name = name
        self.chunks = chunks
        self.bm25 = build_bm25(chunks) if name in ("bm25", "hybrid") else None
        self.model = self.emb = None
        self.query_prefix = ""
        if name in ("vector", "hybrid"):
            self.model, self.emb, model_name = load_vector_store(chunks)
            if "e5" in model_name.lower():
                self.query_prefix = "query: "
        self.reranker = load_reranker(rerank_model) if rerank_model else None

    def _base_order(self, query: str, topn: int):
        if self.name == "bm25":
            return bm25_rank(self.bm25, query, topn)
        vec = vector_rank(self.model, self.emb, query, topn, self.query_prefix)
        if self.name == "vector":
            return vec
        return rrf_fuse([bm25_rank(self.bm25, query, topn), vec], topn)

    def search(self, query: str, topk: int):
        return self.search_with_conf(query, topk)[0]

    def search_with_conf(self, query: str, topk: int):
        """返回 (chunks, 置信分)。置信分 = rerank 池内最高分；无 rerank 时为 None。"""
        if self.reranker is None:
            order = self._base_order(query, max(topk * 10, 50))[:topk]
            return [self.chunks[i] for i in order], None
        pool = self._base_order(query, self.RERANK_POOL)
        pairs = [(query, f"{self.chunks[i]['title']}\n{self.chunks[i]['text']}") for i in pool]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(pool, [float(s) for s in scores]), key=lambda x: x[1], reverse=True)[:topk]
        order = [i for i, _ in ranked]
        return [self.chunks[i] for i in order], ranked[0][1]


# ---------- 检索缓存 ----------

class RetrievalCache:
    """检索结果落盘缓存：同一配置 + 同一问题只算一次，之后秒出。

    语料（chunks.jsonl）、向量模型、rerank pool 任一变化时缓存整体失效重算。
    """

    def __init__(self):
        self.meta = {"version": 2, "rerank_pool": Retriever.RERANK_POOL}
        st = CHUNKS_PATH.stat()
        self.meta["chunks_size"] = st.st_size
        self.meta["chunks_mtime"] = int(st.st_mtime)
        if EMBEDDINGS_META_PATH.exists():
            self.meta["embed_model"] = json.loads(EMBEDDINGS_META_PATH.read_text(encoding="utf-8")).get("model", "")
        self.entries = {}
        if RETRIEVAL_CACHE_PATH.exists():
            try:
                data = json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = {}
            if data.get("meta") == self.meta:
                self.entries = data.get("entries", {})

    @staticmethod
    def _key(retriever, rerank, topk, query):
        return f"{retriever}|{rerank or 'none'}|{topk}|{query}"

    def get(self, retriever, rerank, topk, query):
        return self.entries.get(self._key(retriever, rerank, topk, query))

    def put(self, retriever, rerank, topk, query, entry):
        # 写前先合并磁盘上的最新内容，避免两个进程同时跑时互相覆盖
        merged = {}
        if RETRIEVAL_CACHE_PATH.exists():
            try:
                data = json.loads(RETRIEVAL_CACHE_PATH.read_text(encoding="utf-8"))
                if data.get("meta") == self.meta:
                    merged = data.get("entries", {})
            except json.JSONDecodeError:
                pass
        merged.update(self.entries)
        merged[self._key(retriever, rerank, topk, query)] = entry
        self.entries = merged
        RETRIEVAL_CACHE_PATH.write_text(
            json.dumps({"meta": self.meta, "entries": merged}, ensure_ascii=False),
            encoding="utf-8",
        )


class Searcher:
    """先查检索缓存，未命中才真正构建 Retriever 计算（模型也是按需才加载）。"""

    def __init__(self, retriever_name: str, chunks, rerank_model: Optional[str] = None):
        self.retriever_name = retriever_name
        self.chunks = chunks
        self.rerank_model = rerank_model
        self.by_id = {c["id"]: c for c in chunks}
        self.cache = RetrievalCache()
        self._retriever = None

    def search(self, query: str, topk: int):
        return self.search_with_conf(query, topk)[0]

    def search_with_conf(self, query: str, topk: int):
        entry = self.cache.get(self.retriever_name, self.rerank_model, topk, query)
        if entry is None:
            if self._retriever is None:
                self._retriever = Retriever(self.retriever_name, self.chunks, self.rerank_model)
            print(f"  [检索计算中（缓存未命中，较慢）] {query[:36]}", file=sys.stderr)
            chunks, conf = self._retriever.search_with_conf(query, topk)
            entry = {"ids": [c["id"] for c in chunks], "conf": conf}
            self.cache.put(self.retriever_name, self.rerank_model, topk, query, entry)
        return [self.by_id[i] for i in entry["ids"]], entry.get("conf")


# ---------- 查询改写（中文问题 -> 英文检索词） ----------

REWRITE_SYSTEM = (
    "你是一个检索查询改写器。把用户的中文问题改写成适合在英文技术文档里做关键词检索的英文查询。"
    "只输出改写后的查询词，一行，不要解释，不要加引号。"
    "尽量保留原问题里的英文标识符、参数名和产品名（如 vLLM、SGLang、RadixAttention）。"
)
REWRITE_CACHE_PATH = ROOT / "eval" / "rewrite_cache.json"
_rewrite_cache = None


def rewrite_query(client, model: str, question: str) -> str:
    """调用 LLM 把问题改写成英文检索词，结果落盘缓存（按 模型+问题 键）。"""
    global _rewrite_cache
    if _rewrite_cache is None:
        _rewrite_cache = {}
        if REWRITE_CACHE_PATH.exists():
            try:
                _rewrite_cache = json.loads(REWRITE_CACHE_PATH.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                _rewrite_cache = {}
    key = f"{model}|{question}"
    if key not in _rewrite_cache:
        out = call_llm(client, model, REWRITE_SYSTEM, question)
        _rewrite_cache[key] = out.splitlines()[0].strip().strip('"') if out else ""
        REWRITE_CACHE_PATH.write_text(
            json.dumps(_rewrite_cache, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return _rewrite_cache[key]


def make_search_query(question: str, client, model: str) -> str:
    """检索用查询 = 原文 + 英文改写（跨语言文档检索时两者拼接效果最好）。"""
    rewritten = rewrite_query(client, model, question)
    return f"{question} {rewritten}".strip() if rewritten else question


# ---------- 生成：原样 prompt ----------

ENV_PATH = ROOT / ".env"


def load_env_file(path: Path = ENV_PATH):
    """从项目根目录 .env 读 KEY=VALUE；已存在的环境变量优先。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


def get_llm():
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")
    model = os.environ.get("MODEL_NAME")
    missing = [k for k, v in {"OPENAI_API_KEY": api_key, "OPENAI_BASE_URL": base_url, "MODEL_NAME": model}.items() if not v]
    if missing:
        raise SystemExit(f"缺少环境变量：{', '.join(missing)}（PowerShell 用 $env:OPENAI_API_KEY='...' 设置）")
    client = OpenAI(api_key=api_key, base_url=base_url)
    return client, model


def call_llm(client, model, system, user, temperature=0.0):
    for attempt in range(2):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature,
            )
            return (r.choices[0].message.content or "").strip()
        except Exception as e:  # noqa: BLE001
            if attempt == 1:
                raise
            print(f"  [重试] {type(e).__name__}: {e}", file=sys.stderr)


PARENT_MAX_CHARS = 5000
CONTEXT_MAX_CHARS = 8000
_PARENTS = None
_PARENT_CHUNKS = None


def load_parents():
    global _PARENTS
    if _PARENTS is None:
        _PARENTS = {}
        if PARENTS_PATH.exists():
            with PARENTS_PATH.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        p = json.loads(line)
                        _PARENTS[p["id"]] = p
    return _PARENTS


def parent_chunks():
    global _PARENT_CHUNKS
    if _PARENT_CHUNKS is None:
        _PARENT_CHUNKS = defaultdict(list)
        for c in load_chunks():
            if c.get("parent"):
                _PARENT_CHUNKS[c["parent"]].append(c)
    return _PARENT_CHUNKS


def chunk_window(hit, siblings):
    """父节过长时退回：命中 chunk + 同父节相邻 chunk，拼到 PARENT_MAX_CHARS 为止。"""
    try:
        pos = next(i for i, c in enumerate(siblings) if c["id"] == hit["id"])
    except StopIteration:
        return hit["text"][:PARENT_MAX_CHARS]
    lo = hi = pos
    total = len(siblings[pos]["text"])
    while True:
        grew = False
        if hi + 1 < len(siblings) and total + len(siblings[hi + 1]["text"]) <= PARENT_MAX_CHARS:
            hi += 1
            total += len(siblings[hi]["text"])
            grew = True
        if lo - 1 >= 0 and total + len(siblings[lo - 1]["text"]) <= PARENT_MAX_CHARS:
            lo -= 1
            total += len(siblings[lo]["text"])
            grew = True
        if not grew:
            break
    return "\n\n".join(c["text"] for c in siblings[lo:hi + 1])[:PARENT_MAX_CHARS]


def build_context(retrieved):
    parents = load_parents()
    sibs = parent_chunks()
    seen = set()
    docs = []
    total = 0
    for c in retrieved:
        pid = c.get("parent")
        if pid and pid in seen:
            continue
        parent = parents.get(pid) if pid else None
        if parent:
            seen.add(pid)
            title = parent.get("title") or c["title"]
            text = parent["text"]
            if len(text) > PARENT_MAX_CHARS:
                text = chunk_window(c, sibs.get(pid, []))
        else:
            title, text = c["title"], c["text"]
        if total and total + len(text) > CONTEXT_MAX_CHARS:
            break
        docs.append(f"[{len(docs) + 1}] {title}\n{text}")
        total += len(text)
    return "\n".join(docs)


def build_prompt(question: str, retrieved):
    return f"资料：\n{build_context(retrieved)}\n\n问题：{question}"


# ---------- 打分 ----------

def char_f1(pred: str, gold: str) -> float:
    p = Counter(c for c in re.sub(r"\s", "", pred))
    g = Counter(c for c in re.sub(r"\s", "", gold))
    common = sum((p & g).values())
    if not common:
        return 0.0
    precision = common / max(1, sum(p.values()))
    recall = common / max(1, sum(g.values()))
    return 2 * precision * recall / (precision + recall)


STOP_WORDS_EN = set(
    "the and for with that this from are was were will can not use used using into "
    "when then than its has have had how what which their there they them also more "
    "most such only other some over very each both between under about after before "
    "while where your you".split()
)


def ungrounded_terms(pred: str, context: str):
    """词面落地检查：回答里的数字/英文术语，资料原文里找不到的。仅作 judge 之外的第二信号。"""
    ctx = context.lower()
    out = []
    for tok in re.findall(r"\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_\-]{2,}", pred):
        t = tok.lower().strip("-_")
        if t in STOP_WORDS_EN or (t.isalpha() and len(t) < 3):
            continue
        if t.replace(".", "").isdigit() and len(t) < 2:
            continue
        if t in ctx:
            continue
        if t.isalpha() and ((t + "s") in ctx or (t.endswith("s") and t[:-1] in ctx)):
            continue
        out.append(tok)
    return sorted(set(out))


def is_identifier_like(tok: str) -> bool:
    """标识符类词：带下划线（环境变量/参数名/函数名）或字母数字混合（如 FP8）。"""
    if "_" in tok:
        return True
    return any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok) and "-" not in tok


def grounding_refusal_terms(pred: str, context: str):
    """落地拒答闸门：只取未落地词里的标识符类（品牌名等常见词不触发拒答）。"""
    return [t for t in ungrounded_terms(pred, context) if is_identifier_like(t)]


JUDGE_PROMPT = (
    "你是严格的答案评审。给你资料（模型作答时看到的原文）、问题、标准答案、模型回答，请输出 JSON（不要其它文字）：\n"
    '{"score": 0到5的整数, "hallucination": true或false, "beyond_gold": true或false}\n'
    "score：按标准答案给分，5=完全正确且完整，3=部分正确，0=完全错误；\n"
    "hallucination：回答里是否出现资料不支持或与资料矛盾的具体事实/数字/结论（无中生有 = true）；"
    "回答比标准答案更详细、但内容出自资料，不算；\n"
    "beyond_gold：回答是否包含标准答案之外、但资料支持的正确内容（更详细/有补充 = true）。"
)


def judge_answer(client, model, question, gold, pred, context="") -> Optional[dict]:
    user = f"资料：\n{context}\n\n问题：{question}\n标准答案：{gold}\n模型回答：{pred}"
    try:
        out = call_llm(client, model, JUDGE_PROMPT, user)
        m = re.search(r"\{.*\}", out, re.S)
        if not m:
            return None
        return json.loads(m.group(0))
    except Exception as e:  # noqa: BLE001
        print(f"  [judge 失败] {e}", file=sys.stderr)
        return None


# ---------- 主流程 ----------

def cmd_search(searcher: Searcher, keyword: str, topk: int):
    hits = searcher.search(keyword, topk)
    for c in hits:
        snippet = re.sub(r"\s+", " ", c["text"])[:160]
        print(f"- {c['id']}\n    {c['title']}\n    {snippet}...")


def run_eval(args):
    chunks = load_chunks()
    questions = load_questions()
    searcher = Searcher(args.retriever, chunks, args.rerank)

    rewrite_on = args.rewrite == "llm"
    client = model = None
    if args.answer == "api" or args.judge == "api":
        client, model = get_llm()
    elif rewrite_on:
        try:
            client, model = get_llm()
        except SystemExit as e:
            print(f"[改写] 缺少 API 配置，本次跳过查询改写：{e}", file=sys.stderr)
            rewrite_on = False

    hit_total = hit_ok = 0
    boundary_total = boundary_ok = 0
    f1_scores, judge_scores = [], []
    halluc = beyond = judged = 0
    grounding_total = grounding_suspect = grounding_refused = 0
    refused_total = 0
    threshold = args.min_rerank_score
    grounding_refuse = args.grounding_refuse

    print(f"配置：retriever={args.retriever} rerank={args.rerank or 'none'} topk={args.topk} rewrite={'llm' if rewrite_on else 'none'} answer={args.answer} judge={args.judge} min_rerank_score={threshold} grounding_refuse={grounding_refuse}")
    print(f"评测题：{len(questions)} 道\n")

    for q in questions:
        qid = q.get("id", "?")
        qtype = q.get("type", "fact")
        question = q["question"]
        search_q = make_search_query(question, client, model) if rewrite_on else question
        retrieved, conf = searcher.search_with_conf(search_q, args.topk)
        ret_ids = [c["id"] for c in retrieved]
        refused = threshold is not None and conf is not None and conf < threshold

        line = f"[{qid}] {qtype} | 检索: " + ", ".join(ret_ids)
        if conf is not None:
            line += f" | 置信: {conf:.2f}"
        if refused:
            line += f" | 低置信拒答({threshold})"
        gold_ids = q.get("gold_chunk_ids") or []

        if qtype != "boundary":
            hit_total += 1
            if any(g in ret_ids for g in gold_ids):
                hit_ok += 1
                line += " | Hit@K: 命中"
            else:
                line += " | Hit@K: 未命中"

        if args.answer == "api":
            if refused:
                pred = "不知道"
                refused_total += 1
            else:
                pred = call_llm(client, model, SYSTEM_PROMPT, build_prompt(question, retrieved))
            context = build_context(retrieved)
            if qtype == "boundary":
                boundary_total += 1
                if any(w in pred for w in ABSTAIN_WORDS):
                    boundary_ok += 1
                    line += " | 拒答: 通过"
                else:
                    line += " | 拒答: 未拒答"
            else:
                miss = ungrounded_terms(pred, context)
                gref = [t for t in miss if is_identifier_like(t)]
                if grounding_refuse and gref:
                    grounding_refused += 1
                    line += f" | 落地拒答({', '.join(gref[:3])})"
                    pred = "不知道"
                if q.get("gold_answer"):
                    f1 = char_f1(pred, q["gold_answer"])
                    f1_scores.append(f1)
                    line += f" | F1: {f1:.2f}"
                grounding_total += 1
                if miss:
                    grounding_suspect += 1
                line += f" | 落地可疑: {len(miss)}"
                if miss:
                    line += f"({', '.join(miss[:3])})"

            if args.judge == "api" and q.get("gold_answer") and qtype != "boundary":
                j = judge_answer(client, model, question, q["gold_answer"], pred, context)
                if j:
                    judged += 1
                    if isinstance(j.get("score"), (int, float)):
                        judge_scores.append(float(j["score"]))
                    if j.get("hallucination"):
                        halluc += 1
                    if j.get("beyond_gold"):
                        beyond += 1
                    line += f" | judge: {j.get('score')} 编造:{j.get('hallucination')} 超出gold:{j.get('beyond_gold')}"
        print(line)

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "name": args.name or f"{args.retriever}-top{args.topk}-{args.answer}",
        "retriever": args.retriever,
        "rerank": args.rerank or "none",
        "topk": args.topk,
        "rewrite": "llm" if rewrite_on else "none",
        "min_rerank_score": threshold,
        "grounding_refuse": grounding_refuse,
        "answer": args.answer,
        "judge": args.judge,
    }
    if hit_total:
        record["hit_at_k"] = round(hit_ok / hit_total, 4)
    if f1_scores:
        record["answer_f1"] = round(sum(f1_scores) / len(f1_scores), 4)
    if boundary_total:
        record["boundary_ok_rate"] = round(boundary_ok / boundary_total, 4)
    if judged:
        record["judge_score"] = round(sum(judge_scores) / len(judge_scores), 3)
        record["hallucination_rate"] = round(halluc / judged, 4)
        record["beyond_gold_rate"] = round(beyond / judged, 4)
    if grounding_total:
        record["grounding_suspect_rate"] = round(grounding_suspect / grounding_total, 4)
        if grounding_refuse:
            record["grounding_refused_rate"] = round(grounding_refused / grounding_total, 4)
    if threshold is not None:
        record["refused_rate"] = round(refused_total / len(questions), 4)

    # 与上一次对比
    prev = None
    if HISTORY_PATH.exists():
        lines = [l for l in HISTORY_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            prev = json.loads(lines[-1])

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n" + "=" * 52)
    print(f"{'指标':<20}{'上次':>12}{'本次':>12}{'变化':>10}")
    print("-" * 52)
    for key, label in (
        ("hit_at_k", f"Hit@{args.topk}"),
        ("answer_f1", "答案 F1"),
        ("boundary_ok_rate", "边界拒答率"),
        ("judge_score", "judge 均分"),
        ("hallucination_rate", "编造率"),
        ("beyond_gold_rate", "超出标准答案率"),
        ("grounding_suspect_rate", "落地可疑率"),
        ("grounding_refused_rate", "落地拒答率"),
        ("refused_rate", "低置信拒答率"),
    ):
        if key not in record:
            continue
        cur = record[key]
        if prev and key in prev:
            delta = cur - prev[key]
            print(f"{label:<20}{prev[key]:>12.4f}{cur:>12.4f}{delta:>+10.4f}")
        else:
            print(f"{label:<20}{'-':>12}{cur:>12.4f}{'-':>10}")
    print(f"\n已追加到 eval/history.jsonl（共 {sum(1 for _ in HISTORY_PATH.open(encoding='utf-8'))} 条）")


def main():
    load_env_file()
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", default=None, help="先搜 chunk：打印关键词命中的 chunk id")
    ap.add_argument(
        "--retriever",
        default=cfg["retriever"],
        choices=["bm25", "vector", "hybrid"],
        help="默认值来自 eval/config.json；只跑 BM25 基线用 --retriever bm25",
    )
    ap.add_argument(
        "--rerank",
        default=cfg["rerank"],
        help="cross-encoder 重排模型名，默认值来自 eval/config.json；传 none 关闭重排",
    )
    ap.add_argument("--topk", type=int, default=cfg["topk"])
    ap.add_argument(
        "--min-rerank-score",
        type=float,
        default=cfg.get("min_rerank_score"),
        help="rerank 最高分低于该阈值时直接拒答「不知道」；默认值来自 eval/config.json，null 表示关闭",
    )
    ap.add_argument(
        "--grounding-refuse",
        action=argparse.BooleanOptionalAction,
        default=cfg.get("grounding_refuse", False),
        help="回答里出现资料原文找不到的标识符类词（带下划线或字母数字混合）时拒答「不知道」；默认值来自 eval/config.json",
    )
    ap.add_argument(
        "--rewrite",
        default=cfg["rewrite"],
        choices=["none", "llm"],
        help="llm=检索前用模型把中文问题改写成英文关键词（默认，需 API）；none=原样检索",
    )
    ap.add_argument("--answer", default=cfg["answer"], choices=["none", "api"])
    ap.add_argument("--judge", default=cfg["judge"], choices=["none", "api"])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    args.topk = int(args.topk)
    if args.rerank and args.rerank.lower() == "none":
        args.rerank = None

    chunks = load_chunks()
    if args.search:
        cmd_search(Searcher(args.retriever, chunks, args.rerank), args.search, args.topk)
        return
    run_eval(args)


if __name__ == "__main__":
    main()
