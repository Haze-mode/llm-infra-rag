# LLM 推理知识库 RAG 助手

以 vLLM / SGLang 官方文档为语料，自建 50 题中英跨语言评测集，逐项对比检索与生成优化的效果。

当前进度：**M2 rerank 已完成**（BM25 + E5 向量 RRF + bge-reranker-v2-m3，新切分 + BM25 停用词修复后 Hit@3 = 0.6750）；下一步生成评测（M3）与 demo（M4）。

完整实验记录（博客）：
- [docs/blog-m0.md](docs/blog-m0.md)：先造尺子 + BM25 基线（M0）
- [docs/blog.md](docs/blog.md)：从 BM25 到 Rerank（旧切分，0.3250 → 0.6000）
- [docs/blog-rechunk.md](docs/blog-rechunk.md)：小切检索、大切作答：重切语料（0.6000 → 0.7000）
- [docs/blog-idf-pitfall.md](docs/blog-idf-pitfall.md)：12 个中文 chunk 的 IDF 离群坑（BM25 0.1250 → 0.3000）

## 目录

```
llm-infra-rag/
├── scripts/
│   ├── fetch_corpus.py    # 浅克隆 vLLM/SGLang 仓库，只取 docs/
│   ├── chunk.py           # 结构感知切分：md/mdx -> chunk（chunks.jsonl）+ 父节（parents.jsonl）
│   └── embed.py           # chunk 向量化（corpus/embeddings.npy）
├── eval/
│   ├── questions.json     # 50 题评测集（fact 25 / compare 15 / boundary 10）
│   ├── config.json        # 默认评测配置（retriever / rerank / topk / answer / judge）
│   ├── run.py             # 一键评测：bm25/vector/hybrid + 可选 rerank/生成/判分 + 历史对比
│   ├── history.jsonl      # 每次评测结果（自动追加）
│   └── retrieval_cache.json  # 检索结果缓存（.gitignore，删掉可强制重算）
├── corpus/                # 语料、chunk、父节与向量（.gitignore，不入库）
├── docs/
│   ├── blog-m0.md         # 博客：造尺子 + BM25 基线（M0）
│   ├── blog.md            # 博客：从 BM25 到 Rerank（旧切分）
│   ├── blog-rechunk.md    # 博客：小切检索、大切作答（重切后 0.7000）
│   └── blog-idf-pitfall.md # 博客：12 个中文 chunk 的 IDF 坑
└── requirements.txt
```

## 快速开始（Windows PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) 抓语料（浅克隆两个仓库，只取 docs/）
python scripts/fetch_corpus.py

# 2) 切 chunk：703 个文档 -> 12449 个 chunk（平均 240 token，上限 400）+ 7493 个父节
python scripts/chunk.py

# 3) 只跑 BM25 检索基线（不需要 API key；--rerank none 关掉默认的 rerank）
python eval/run.py --retriever bm25 --rerank none --topk 3 --name m0-bm25-baseline

# 4) 向量 / 混合检索（不带 rerank）：先算 embeddings（默认 multilingual-e5-base，从 hf-mirror 下约 1.1GB）
python scripts/embed.py
python eval/run.py --retriever vector --rerank none --topk 3 --name m1-vector-e5
python eval/run.py --retriever hybrid --rerank none --topk 3 --name m1-hybrid-e5

# 5) 默认配置（M2）：eval/config.json 里已指定 hybrid + bge-reranker-v2-m3，直接运行即可
#    （首次会下 rerank 模型约 2.2GB，之后走本地缓存）
python eval/run.py
python eval/run.py --name m2-hybrid-bge-rerank

# 6) 查 chunk id
python eval/run.py --search "PagedAttention"
python eval/run.py --retriever vector --search "分块预填充"
```

检索结果会缓存到 `eval/retrieval_cache.json`（不入库）：CPU 上 rerank 每题约 1 分钟，同一配置第一次跑 50 题要慢慢算完，之后重复运行（包括只改 `--answer` / `--judge`）直接读缓存，秒出。删掉该缓存文件可强制重算。

## 切分说明

`scripts/chunk.py` 是结构感知切分器：

- 逐行状态机识别 ``` / ~~~ 代码围栏，围栏内的 `#` 不当标题；块分 `code` / `table` / `para` 三类，代码块原样保留（本轮保留 6170 个），表格超长拆组时重复表头两行（保留 824 个）；
- 长度按 embedding 模型（multilingual-e5-base）的 tokenizer 计，`--max-tokens` 默认 400、`--overlap-tokens` 默认 50、`--min-section-tokens` 默认 40；overlap 按完整句子/整词回退，不切在词中间；
- 过小的小节（< 40 token）并入相邻同父标题的小节（本轮合并 548 次）；
- 每条 chunk 带 `parent`（父节 id）与 `line`（原文起始行号），父节全文写入 `corpus/parents.jsonl`；
- 小切检索、大切作答：Hit@K 仍按 chunk 算；`--answer api` 生成时 `build_prompt` 把命中的 chunk 展开成所属父节全文（同父节去重，父节超过 5000 字符时退回命中 chunk + 同父节相邻 chunk，资料总量上限 8000 字符）；
- BM25 的 `tokenize()`（eval/run.py）过滤中文停用词和单字中文 token（文档/查询两侧一致）——不过滤时中文虚词在英文语料里 IDF 爆表，12 个含中文示例 chunk 会霸榜（见 [docs/blog-idf-pitfall.md](docs/blog-idf-pitfall.md)）。

## 评测集

`eval/questions.json` 共 50 题，每题字段：`id`、`type`、`question`、`gold_answer`、`gold_chunk_ids`。

| 类型 | 数量 | 说明 |
|---|---|---|
| `fact` | 25 | 事实问答，答案在单一/少数 chunk 内 |
| `compare` | 15 | 需要对比两个来源或两个机制 |
| `boundary` | 10 | 文档里没有的信息，应回答「不知道」；不参与 Hit@K |

题目均为中文提问（夹带技术术语），语料为英文文档，用来测跨语言检索。

## 当前结果

新切分（12449 chunk + 7493 父节）下，同一套 40 道计分题：

| 阶段 | 配置 | Hit@3 |
|---|---|---|
| M0 | BM25 + jieba 分词（已过滤中文停用词 / 单字中文 token），top-3 | 0.3000（12/40） |
| M1 | 向量检索 multilingual-e5-base，top-3 | 0.3250（13/40） |
| M1 | BM25 + E5 向量 RRF 混合（k=60），top-3 | 0.4250（17/40） |
| M2 | 混合 top-50 + bge-reranker-v2-m3 cross-encoder 重排，top-3 | 0.6750（27/40） |

说明：40 道非 boundary 题参与 Hit@K。旧切分（17461 chunk，600 字硬切、删代码块）下的演进对照：BM25 0.3250 → MiniLM 0.3250 → e5 0.3750 → 混合 0.4750 → rerank 0.6000，详见 [docs/blog.md](docs/blog.md)；重切后的变化与三笔隐性成本见 [docs/blog-rechunk.md](docs/blog-rechunk.md)；BM25 调 `tokenize()` 过滤中文虚词前后对比见 [docs/blog-idf-pitfall.md](docs/blog-idf-pitfall.md)。

另：新切分下混合 top-50 含 gold 的题 30/40（rerank 理论上限 0.750）；BM25 未过滤中文停用词时只有 0.1250（12 个含中文示例 chunk 靠中文虚词高 IDF 霸榜），过滤后回到 0.3000。分词修复前默认配置是 0.7000（28/40，池覆盖 31/40）：修复后 BM25 候选池不再被中文脏块占位，Q33 的 gold 从 RRF 融合第 50 名掉出 top-50，池覆盖 31→30，rerank 兑现率不变（28/31 → 27/30），M2 因此从 0.7000 变为 0.6750。

## 完整评测（需要 OpenAI 兼容 API）

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://your-endpoint/v1"
$env:MODEL_NAME = "your-model"
python eval/run.py --retriever bm25 --rerank none --answer api --judge api --name m0-bm25-baseline
```

`--retriever` / `--rerank` / `--topk` 等的默认值来自 `eval/config.json`（当前为 M2 配置），命令行参数优先于配置文件。
`--answer api` 生成答案并算字符 F1 / boundary 拒答率；`--judge api` 额外让模型评 0-5 分并判断是否编造。

## 下一步

- M1 / M2 已完成：向量检索 + RRF 混合 + cross-encoder rerank
- 切分重做（结构感知 + 父子块）已完成；BM25 中文停用词过滤已修
- M3：生成评测（F1、拒答率、编造率）—— `--answer api --judge api` 已就绪，缺 API 配置
- M4：FastAPI + demo 页面

## 版权

保留所有权利（All rights reserved）。本仓库仅公开供查看，未授予复制、修改、分发或商用许可。
