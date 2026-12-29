# LLM 推理知识库 RAG 助手

以 vLLM / SGLang 官方文档为语料，自建 50 题中英跨语言评测集，逐项对比检索与生成优化的效果。

当前进度：**M1 混合检索已完成**（BM25 + 多语言向量 + RRF，Hit@3 = 0.4750）；下一步 rerank 与生成评测。

## 目录

```
llm-infra-rag/
├── scripts/
│   ├── fetch_corpus.py    # 浅克隆 vLLM/SGLang 仓库，只取 docs/
│   ├── chunk.py           # md/mdx -> chunk（corpus/chunks.jsonl）
│   └── embed.py           # chunk 向量化（corpus/embeddings.npy）
├── eval/
│   ├── questions.json     # 50 题评测集（fact 25 / compare 15 / boundary 10）
│   ├── run.py             # 一键评测：bm25/vector/hybrid + 可选生成/判分 + 历史对比
│   └── history.jsonl      # 每次评测结果（自动追加）
├── corpus/                # 语料与向量（.gitignore，不入库）
└── requirements.txt
```

## 快速开始（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) 抓语料（浅克隆两个仓库，只取 docs/）
python scripts/fetch_corpus.py

# 2) 切 chunk：703 个文档 -> 17461 个 chunk（平均 397 字，单条上限 600）
python scripts/chunk.py

# 3) 只跑 BM25 检索基线（不需要 API key）
python eval/run.py --retriever bm25 --topk 3 --name m0-bm25-baseline

# 4) 向量 / 混合检索：先算 embeddings（从 hf-mirror 下模型，约 470MB）
python scripts/embed.py
python eval/run.py --retriever vector --topk 3 --name m1-vector-minilm
python eval/run.py --retriever hybrid --topk 3 --name m1-hybrid-rrf

# 5) 查 chunk id
python eval/run.py --search "PagedAttention"
python eval/run.py --retriever vector --search "分块预填充"
```

## 评测集

`eval/questions.json` 共 50 题，每题字段：`id`、`type`、`question`、`gold_answer`、`gold_chunk_ids`。

| 类型 | 数量 | 说明 |
|---|---|---|
| `fact` | 25 | 事实问答，答案在单一/少数 chunk 内 |
| `compare` | 15 | 需要对比两个来源或两个机制 |
| `boundary` | 10 | 文档里没有的信息，应回答「不知道」；不参与 Hit@K |

题目均为中文提问（夹带技术术语），语料为英文文档，用来测跨语言检索。

## 当前结果

| 阶段 | 配置 | Hit@3 |
|---|---|---|
| M0 | BM25 + jieba 分词，top-3 | 0.3250（13/40） |
| M1 | 向量检索 MiniLM-L12-v2（max_seq 128，59% chunk 被截断），top-3 | 0.3250（13/40） |
| M1 | 向量检索 multilingual-e5-base（512 token，query/passage 前缀），top-3 | 0.3750（15/40） |
| M1 | BM25 + E5 向量 RRF 混合（k=60），top-3 | 0.4750（19/40） |

说明：40 道非 boundary 题参与 Hit@K；BM25 只认字面，问题里带英文术语的题容易命中，纯中文表述的题基本全灭。MiniLM 只能看前 128 token，单独看不比 BM25 强；换成检索专用的 multilingual-e5-base 后单向量升到 0.3750，两路排名互补，RRF 融合后从中 13 题提升到 19 题。另：按"gold 所在文件出现在 top-3"算，BM25 25/40、E5 向量 23/40、混合 27/40，说明大量失手其实是撞到了同文件的相邻 chunk。

## 完整评测（需要 OpenAI 兼容 API）

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://your-endpoint/v1"
$env:MODEL_NAME = "your-model"
python eval/run.py --answer api --judge api --name m0-bm25-baseline
```

`--answer api` 生成答案并算字符 F1 / boundary 拒答率；`--judge api` 额外让模型评 0-5 分并判断是否编造。

## 下一步

- M1 已完成：向量检索 + BM25 RRF 混合
- M2：rerank
- M3：生成评测（F1、拒答率、编造率）
- M4：FastAPI + demo 页面

## 版权

保留所有权利（All rights reserved）。本仓库仅公开供查看，未授予复制、修改、分发或商用许可。
