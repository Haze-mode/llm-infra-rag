# LLM 推理知识库 RAG 助手

以 vLLM / SGLang 官方文档为语料，自建 50 题中英跨语言评测集，逐项对比检索与生成优化的效果。

当前进度：**默认配置 = hybrid + bge-reranker-v2-m3 + 查询改写（rewrite=llm）+ 低置信拒答（min_rerank_score 0.93）+ 标识符落地拒答（grounding_refuse=true）**，Hit@3 **0.8500**（34/40；纯检索器对照 0.6750）、答案 F1 **0.5620**、边界拒答 10/10、judge 均分 3.825、编造率 0.025（judge v2 口径；20 条独立复核发现该口径偏宽，见下）、低置信拒答率 0.20（10/50，全是 boundary）、标识符落地拒答率 0.00（0/40 触发）；**M4 FastAPI demo 已完成并附 Dockerfile**（`python app/server.py`，页面显示置信分与拒答），**站点已发到 `gh-pages` 分支**（`site/index.html`）。

完整实验记录（博客）：
- [docs/blog-guide.md](docs/blog-guide.md)：**导读（先读这篇）**：完整流程、数字总表、术语表与诚实边界
- [docs/blog-m0.md](docs/blog-m0.md)：先造尺子 + BM25 基线（M0）
- [docs/blog.md](docs/blog.md)：从 BM25 到 Rerank（旧切分，0.3250 → 0.6000）
- [docs/blog-rechunk.md](docs/blog-rechunk.md)：小切检索、大切作答：重切语料（0.6000 → 0.7000）
- [docs/blog-idf-pitfall.md](docs/blog-idf-pitfall.md)：12 个中文 chunk 的 IDF 离群坑（BM25 0.1250 → 0.3000）
- [docs/blog-m3-judge.md](docs/blog-m3-judge.md)：M3 第一次真跑：F1 0.38、编造率 0.45 → 0.05 的 judge 口径修正
- [docs/blog-rewrite.md](docs/blog-rewrite.md)：简明 prompt、词面落地检查、查询改写、低置信拒答：Hit@3 0.675 → 0.85
- [docs/blog-launch.md](docs/blog-launch.md)：上线准备记：judge 20 条复核、标识符落地拒答、Pages/Docker 部署、换 bge-m3 embedding 对照

## 目录

```
llm-infra-rag/
├── scripts/
│   ├── fetch_corpus.py    # 浅克隆 vLLM/SGLang 仓库，只取 docs/
│   ├── chunk.py           # 结构感知切分：md/mdx -> chunk（chunks.jsonl）+ 父节（parents.jsonl）
│   └── embed.py           # chunk 向量化（corpus/embeddings.npy）
├── eval/
│   ├── questions.json     # 50 题评测集（fact 25 / compare 15 / boundary 10）
│   ├── config.json        # 默认评测配置（retriever / rerank / topk / rewrite / min_rerank_score / answer / judge）
│   ├── run.py             # 一键评测：bm25/vector/hybrid + 可选 查询改写/rerank/低置信拒答/生成/判分 + 历史对比
│   ├── history.jsonl      # 每次评测结果（自动追加）
│   ├── calib_20.json      # judge 20 条校准标注（资料、回答、旧/新判定、Claude 独立复核标签）
│   ├── calib_20.md        # 同上对照阅读版
│   ├── calib_score.py     # 一致率 + Cohen's kappa
│   ├── grounding_check.py # 词面落地检查小工具（回答里出现、资料里找不到的词）
│   ├── retrieval_cache.json  # 检索结果缓存（.gitignore，删掉可强制重算）
│   └── rewrite_cache.json    # 查询改写缓存（.gitignore，删掉可重算）
├── app/
│   ├── server.py          # M4 demo：FastAPI POST /ask（检索 + 生成）
│   └── static/index.html  # demo 单页：提问 → 回答 + top-3 来源 + 耗时
├── site/index.html        # 项目复盘站点（单文件，gh-pages 分支同款）
├── Dockerfile             # demo 容器（python:3.14-slim；.dockerignore 排除 .env / 语料备份等）
├── .env.example           # API 配置模板（复制为 .env）
├── corpus/                # 语料、chunk、父节与向量（.gitignore，不入库）
├── docs/
│   ├── blog-m0.md         # 博客：造尺子 + BM25 基线（M0）
│   ├── blog.md            # 博客：从 BM25 到 Rerank（旧切分）
│   ├── blog-rechunk.md    # 博客：小切检索、大切作答（重切后 0.7000）
│   ├── blog-idf-pitfall.md # 博客：12 个中文 chunk 的 IDF 坑
│   ├── blog-m3-judge.md   # 博客：M3 生成评测与 judge 口径修正
│   ├── blog-rewrite.md    # 博客：简明 prompt / 落地检查 / 查询改写 / 低置信拒答
│   └── blog-launch.md     # 博客：judge 复核 / 标识符拒答 / 部署 / bge-m3 对照
└── requirements.txt
```

## 快速开始（Windows PowerShell）

```powershell
python -m venv .venv          # 已验证环境：Python 3.14（requirements.txt 按此锁定版本）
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

# 5) 默认配置（M2 + 查询改写 + 低置信拒答）：eval/config.json 指定 hybrid + bge-reranker-v2-m3
#    + rewrite=llm + min_rerank_score=0.93，直接运行即可；rewrite 要调 API（见下方「完整评测」，
#    没配 .env 会自动跳过并提示）；rerank 最高分低于 0.93 直接拒答「不知道」
#    （首次会下 rerank 模型约 2.2GB，之后走本地缓存）
python eval/run.py
python eval/run.py --rewrite none --name m2-hybrid-bge-rerank

# 6) 查 chunk id
python eval/run.py --search "PagedAttention"
python eval/run.py --retriever vector --search "分块预填充"

# 7) M4 demo：FastAPI + 单页（默认 http://127.0.0.1:8000）
python app/server.py
```

检索结果会缓存到 `eval/retrieval_cache.json`（不入库，每条含 rerank 置信分），查询改写结果缓存在 `eval/rewrite_cache.json`（不入库）：CPU 上 rerank 每题约 1 分钟，同一配置第一次跑 50 题要慢慢算完，之后重复运行（包括只改 `--answer` / `--judge`）直接读缓存，秒出。删掉缓存文件可强制重算。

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
| M1 | BM25 + E5 向量 RRF 混合（k=60），top-3 | 0.4500（18/40） |
| M2 | 混合 top-50 + bge-reranker-v2-m3 cross-encoder 重排，top-3 | 0.6750（27/40） |
| M2 | 上 + 查询改写（glm-4-flash 把中文问题改写成英文检索词，原文+改写拼接检索），top-3 | 0.8500（34/40） |

说明：40 道非 boundary 题参与 Hit@K。旧切分（17461 chunk，600 字硬切、删代码块）下的演进对照：BM25 0.3250 → MiniLM 0.3250 → e5 0.3750 → 混合 0.4750 → rerank 0.6000，详见 [docs/blog.md](docs/blog.md)；重切后的变化与三笔隐性成本见 [docs/blog-rechunk.md](docs/blog-rechunk.md)；BM25 调 `tokenize()` 过滤中文虚词前后对比见 [docs/blog-idf-pitfall.md](docs/blog-idf-pitfall.md)。

另：新切分下混合 top-50 含 gold 的题 30/40（rerank 理论上限 0.750）；BM25 未过滤中文停用词时只有 0.1250（12 个含中文示例 chunk 靠中文虚词高 IDF 霸榜），过滤后回到 0.3000。分词修复前默认配置是 0.7000（28/40，池覆盖 31/40）：修复后 BM25 候选池不再被中文脏块占位，Q33 的 gold 从 RRF 融合第 50 名掉出 top-50，池覆盖 31→30，rerank 兑现率不变（28/31 → 27/30），M2 因此从 0.7000 变为 0.6750。

bge-m3 对照（未换默认，详见 [docs/blog-launch.md](docs/blog-launch.md) 第五节）：同一份切分上 BAAI/bge-m3（1024 维）纯向量 **0.7750**（e5 0.3250）、纯混合 0.5500、默认配置（hybrid + rerank + 改写）**0.8500 打平** e5，未命中题完全一致（Q01/Q02/Q13/Q24/Q26/Q33）；且含改写时边界题置信分 0.94 与计分题 0.93 重叠，阈值无法迁移，因此默认 embedding 仍为 multilingual-e5-base。

查询改写实验（已合入，config.json 默认 `rewrite=llm`）：诊断 hybrid top-50 池外的 10 题，8 题是中文问法对不上英文文档（如「投机解码」vs "speculative decoding"，gold 在 BM25 排 891~2215、向量排 484~9025）；只扩池治标不治本（池 50→100→200，混合池覆盖 0.750→0.800→0.825）。改写模拟（40 题，glm-4-flash 改写成英文检索词，原文+改写拼接检索）：池覆盖 30/40→38/40（0.950）。真跑全量（`--answer api --judge api --name m2-rewrite`）：Hit@3 **0.8500**（34/40）、答案 F1 **0.5620**、边界拒答 10/10、judge 均分 3.825、编造率 **0.025**（1/40：Q37，SGLang 侧资料没搜到仍编了说法）、超出标准答案率 0.325、落地可疑率 0.15。剩余 6 道未进 top-3（Q01/Q02/Q13/Q24/Q26/Q33），其中 Q13/Q24/Q26 命中的是同一文档的其他 chunk，父节展开后答案仍被 judge 打 5/3/4。代价：每问多一次 ~1-2 秒的 API 调用；改写 prompt 只看到问题、看不到语料和 gold；原样检索（`--rewrite none`）成绩保留作对照。

M3 生成评测（默认检索配置 + `--answer api --judge api`，glm-4-flash 免费 API）：答案字符 F1 **0.3847**（命中题均值 0.446、未中题 0.258），边界题拒答 **10/10**，judge 均分 **3.60**（0–5），编造率 **0.05**（2/40：Q01、Q38），超出标准答案率 **0.575**（23/40）。judge 口径（v2）：把展开后的资料一起传给 judge，`hallucination` = 回答出现资料不支持或与资料矛盾的具体事实/数字/结论；「资料支持但超出标准答案」单独记 `beyond_gold`。旧口径（judge 看不到资料，只按「出现标准答案之外的具体事实」判）曾把 18/40 标成编造，其中 Q26 是误报（回答细节来自展开的父节原文）。新口径下小模型仍有噪声：Q01 答非所问却判编造、Q29 编出 RadixAttention「基数分割注意力」却漏判——下一步人工标 20 条做校准。

随后两个小实验（都已合入，默认生效）：① `SYSTEM_PROMPT` 要求简明回答 → 答案 F1 **0.5046**（命中题 0.557 / 未中题 0.396），边界拒答 10/10，judge 均分 3.50（5:10 / 4:13 / 3:10 / 2:4 / 0:3），编造率 0.10（4 条全在检索未中的题：Q01、Q24、Q25、Q36，均为编造参数名/错答），超出标准答案率 0.325；② 词面落地检查（回答里的数字/英文术语回查资料原文）→ `grounding_suspect_rate`：简明前 0.3000、简明后 0.1500，抓到 judge 漏判的 Q40 编造指标名，也有 `SGLang`/`vLLM` 通用词误报，只作第二信号。

低置信拒答（已合入，`config.json` 默认 `min_rerank_score: 0.93`）：rerank 池内最高分记作置信分（`Retriever.search_with_conf`，随检索缓存落盘 `version: 2`），低于阈值直接返回「不知道」、不调用生成 API；`run_eval` 多记 `refused_rate`（分母 50），demo `app/server.py` 同逻辑并在页面显示「置信 0.xx」。校准（50 题）：计分题置信分 0.934–1.000，boundary 0.239–0.918，取缝中间的 0.93。真跑（`--answer api --judge api --name m2-rewrite-refuse`）：低置信拒答率 **0.20**（10/50，全是 boundary），计分题 0/40 被误拒；Hit@3 0.8500、答案 F1 0.5620、边界拒答 10/10、judge 均分 3.825、编造率 0.025 均不变。诚实记一笔：唯一编造 Q37 置信分 0.99 没被阈值拦住——rerank 置信只量检索相关性，不量生成是否离开资料（Q37 落在词面落地检查上）；这套题上阈值是域外拒答闸门（省掉 10 次生成调用），不是检索质量计。详见 [docs/blog-rewrite.md](docs/blog-rewrite.md)。

## 完整评测（需要 OpenAI 兼容 API）

```powershell
$env:OPENAI_API_KEY = "sk-..."
$env:OPENAI_BASE_URL = "https://your-endpoint/v1"
$env:MODEL_NAME = "your-model"
python eval/run.py --retriever bm25 --rerank none --answer api --judge api --name m0-bm25-baseline
```

也可以不设环境变量，在项目根目录建 `.env` 写这三行（`OPENAI_API_KEY=...`、`OPENAI_BASE_URL=...`、`MODEL_NAME=...`），`run.py` 启动时自动读取；`.env` 已加入 `.gitignore` 不会提交，同名环境变量优先于 `.env`。

`--retriever` / `--rerank` / `--topk` / `--rewrite` / `--min-rerank-score` / `--grounding-refuse` 等的默认值来自 `eval/config.json`（当前为 M2 + 查询改写 + 低置信拒答 0.93 + 标识符落地拒答配置），命令行参数优先于配置文件；`min_rerank_score: null` 关闭拒答阈值，`--no-grounding-refuse` 关闭标识符落地拒答。
`--answer api` 生成答案并算字符 F1 / boundary 拒答率；`--judge api` 额外让模型评 0–5 分、判断是否编造（资料不支持或与资料矛盾）以及是否超出标准答案（资料支持但比 gold 更详细）。

标识符落地拒答（已合入，`config.json` 默认 `grounding_refuse: true`）：`ungrounded_terms()`（词面落地检查）里只取**标识符类**可疑词——带下划线（环境变量/参数名/函数名，如 `SGLANG_CACHE_DIT_ENABLED`、`sglang_request_duration_seconds`）或字母数字混合（如 `FP8`）——命中就拒答「不知道」，品牌名（`SGLang`/`vLLM`）等通用词不触发。`run_eval` 记 `grounding_refused_rate`（分母 40），demo `app/server.py` 同逻辑并返回 `grounding_terms`；CLI 用 `--grounding-refuse/--no-grounding-refuse` 开关。真跑（`--answer api --judge api --name m2-rewrite-grounding-refuse`）：落地拒答率 **0.0000**（0/40 触发；当前回答里落地可疑的 6 条全是品牌名），Hit@3 0.8500、边界拒答 10/10、编造率 0.025 不变，F1 0.5614 / judge 3.80 的小幅波动来自生成采样不确定性。它是高精度低召回闸门：只堵编造标识符（如早期 Q40 编的 `vLLM_server_uptime`、`sglang_request_duration_seconds`），堵不住「概念性编造」。

judge 校准（`eval/calib_20.json`，20 条 M3 时期样本，由 Claude 对照资料原文逐条独立复核标注，**非人工标注**；跑 `python eval/calib_score.py`）：旧 judge（无资料）一致率 0.40 / kappa -0.04（判真 15 条，复核 7 条，大量把资料支持的正确细节误判成编造）；新 judge（带资料，v2）一致率 0.65 / kappa 0.00——**判真 0 条，7 条编造全部漏判**（如 Q29 把 RadixAttention 说成「按基数分割注意力」、Q38 把 vLLM 的 mori/allgather_reducescatter 说成 SGLang 的 dispatch 模式、Q40 编指标名、Q13 推荐数据并行），只在 Q40 上被词面落地检查抓到 1/7。`beyond_gold` 口径表现好：一致率 0.90 / kappa 0.74。结论：v2 judge 修掉了「资料支持也判编造」的误报，但判编造偏宽——编造率 0.025 是下限不是真值，词面落地与标识符拒答只能补一小块；另发现 Q37 那条「编造」是 judge 误报（诚实回答「SGLang 根因资料中未提及」被判 hallucination，编造出 gold 说法的版本反而判不编造，judge 仍锚在标准答案上）。

## 上线 / 部署

**1）静态站点（GitHub Pages）**：`site/index.html` 是单文件站点，已推到 `gh-pages` 分支。启用一次即可：仓库 Settings → Pages → Build and deployment → Source 选 `Deploy from a branch`，Branch 选 `gh-pages` + `/ (root)`，Save。地址：https://haze-mode.github.io/llm-infra-rag/ 。后续更新站点：

```bash
git worktree add .gh-pages gh-pages
cp site/index.html .gh-pages/index.html
git -C .gh-pages add index.html && git -C .gh-pages commit -m "update site" && git -C .gh-pages push
```

**2）Demo 容器（FastAPI）**：`corpus/` 不入库，先在本地生成（`fetch_corpus.py` → `chunk.py` → `embed.py`），再本地 build 并把镜像推到镜像仓库运行（云平台的 Git 构建拿不到 corpus）：

```bash
docker build -t <registry>/llm-infra-rag-demo:latest .
docker run --rm -p 8000:8000 --env-file .env -e HOST=0.0.0.0 <registry>/llm-infra-rag-demo:latest
# 浏览器打开 http://127.0.0.1:8000
```

- 基础镜像 `python:3.14-slim`，与本地 venv（Python 3.14）对齐；依赖版本全部锁定在 `requirements.txt`；
- 构建默认走 SJTU 国内镜像（`PIP_INDEX_URL=https://mirror.sjtu.edu.cn/pypi/web/simple`，`TORCH_CPU_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu`，可用 `--build-arg` 覆盖）。没用阿里云是因为 pip 只支持 HTTP/1.1，阿里云对 HTTP/1.1 限速到 ~100KB/s；torch 走 CPU 源装 `torch==2.16.0+cpu`，避免默认 CUDA wheel；
- 已实测（2027-01-03）：`docker build` 成功（镜像 2.39GB），容器挂载本地 Hugging Face 缓存 + `HF_HUB_OFFLINE=1` 启动，`GET /` 返回 200，`POST /ask` 加载 e5-base + bge-reranker-v2-m3 并从 `corpus/` 返回 top-3 来源与置信分；
- `.dockerignore` 排除了 `.env`、语料备份与缓存；容器里 API 配置只走环境变量（`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL_NAME`，模板见 `.env.example`）；
- 监听地址用环境变量 `HOST` / `PORT`（本地默认 127.0.0.1:8000）；
- 模型不在镜像里：首次启动会下载 embedding 与 rerank 模型（约 3GB；国内可加 `-e HF_ENDPOINT=https://hf-mirror.com`），也可以挂载已有缓存免下载：`-v ~/.cache/huggingface:/root/.cache/huggingface:ro -e HF_HUB_OFFLINE=1`；CPU 上 rerank 每题约 1 分钟，demo 定位是演示，不适合高并发。

## 下一步

- M1 / M2 已完成：向量检索 + RRF 混合 + cross-encoder rerank + 查询改写（Hit@3 0.8500）+ 低置信拒答（min_rerank_score 0.93）
- 切分重做（结构感知 + 父子块）已完成；BM25 中文停用词过滤已修
- M3 已完成：生成评测 + judge 带资料口径 v2 + 词面落地检查；SYSTEM_PROMPT 简明回答（F1 0.5620）
- M4 已完成：FastAPI + demo 页（`python app/server.py` → http://127.0.0.1:8000，含置信分与拒答）+ Dockerfile
- 标识符落地拒答、judge 20 条独立复核校准已完成（见上）；上线：`gh-pages` 站点 + 容器部署说明（见「上线 / 部署」）
- 下一步（可选）：judge 口径继续收紧（v2 对概念性编造召回为 0）；把落地信号并入拒答的阈值调参；接入人工标注替换 Claude 复核标签

## 版权

保留所有权利（All rights reserved）。本仓库仅公开供查看，未授予复制、修改、分发或商用许可。
