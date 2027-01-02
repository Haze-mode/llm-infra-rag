# 上线准备记：给 judge 记账、给拒答加闸门、把演示推上线，再换 bge-m3 量一次跨语言检索

**摘要**：一天里做了四件事：用 20 条样本独立复核 judge，发现 v2 把 7 条编造全漏、Q37 是误报；把词面落地检查收窄成标识符拒答并入流程；站点上 GitHub Pages、demo 配 Dockerfile 并冒烟测试；换 bge-m3 重嵌入重测跨语言检索（纯向量 0.325→0.775）。

> 接上一篇[《简明 prompt、词面落地检查、查询改写、低置信拒答》](blog-rewrite.md)。那篇收尾时给了三个「下一步」：judge 口径没人校准、落地信号还没并进拒答、项目没上线。这篇是 2027-01-02 一天里做的四件事：① 20 条 judge 独立复核，顺带给 Q37 翻了案；② 把落地信号收窄成「标识符闸门」并入拒答；③ 站点上 GitHub Pages + demo 配 Dockerfile；④ 把 embedding 从 e5 换成 bge-m3，重测跨语言检索：纯向量翻倍（0.325→0.775），但默认配置打平 0.8500、置信阈值也分不开，默认 embedding 不变。

## 一、先翻案：Q37 那条「编造」是 judge 误报

上一篇留下的唯一编造是 Q37（编造率 0.025 = 1/40）：SGLang 侧的对比资料没搜到，模型还是给出了说法。动手做「落地信号并入拒答」之前，先复测 Q37 的真实行为，结果把结论推翻了一半：

- 当前配置下 Q37 的回答是：「SGLang 给的根因资料中未提及。vLLM 的 batch invariance 目前处于 beta 测试阶段，通过设置环境变量 `VLLM_BATCH_INVARIANT` 为 `1` 来启用。」——**诚实、无编造**，F1 0.3818，落地检查只标出品牌名 `SGLang`。
- 把这份诚实回答交给 judge v2 连判 3 次：**3/3 判 `{score: 2, hallucination: true}`**。
- 再构造一个「照抄 gold、编出 SGLang 根因」的编造版喂给 judge 2 次：**2/2 判 `{score: 4, hallucination: false}`**。

judge 还是锚在标准答案上：回答里出现「SGLang」、标准答案里有 SGLang 根因而回答没给 → 判编造；照抄 gold 的编造反而得分高。

## 二、20 条独立复核：judge v2 修了误报，但 7 条编造全漏

校准一直没做，这次拿 M3 时期抽的 `eval/calib_20.json`（20 条，含检索命中/未中、旧 judge 判了和没判的）做一次**独立复核**：由 Claude 对照资料原文逐条标 `human_halluc`（资料不支持或矛盾的具体事实/结论）和 `human_beyond`（资料支持、超出标准答案的正确内容）。**是 AI 独立复核，不是人工标注**——每条都写了 `reviewer: "claude-independent-review"`，这点必须讲清楚。脚本 `eval/calib_score.py` 算一致率和 Cohen's kappa：

| 口径 | 一致率 | kappa | 判真条数 | 复核判真 |
|---|---|---|---|---|
| 旧 judge（不给资料） | 0.40（8/20） | -0.04 | 15 | 7 |
| 新 judge v2（带资料） | 0.65（13/20） | 0.00 | **0** | 7 |
| v2 `beyond_gold` | 0.90（18/20） | 0.74 | — | — |

- 旧口径的毛病是**误报**：10 条「资料支持但超出 gold」的正确细节被判成编造（Q01 的 extensible KV cache、Q26 的量化 KV 细节、Q05 的 Mamba 驱逐顺序……都出自展开的父节原文）。
- v2 修了误报，却走到另一头：20 条一条没判编造，7 条复核认定的编造**全部漏判**——Q29（RadixAttention 说成「按基数分割注意力」）、Q38（把 vLLM 的 mori / allgather_reducescatter 说成 SGLang 的 token dispatch 模式）、Q33（「VLLM 即 Very Large Language Model」+ 把 vLLM 的 per-position 计数安到 SGLang 上）、Q13（答「先用数据并行」并编了原理）、Q02（RadixAttention 适合大规模文本分类/机器翻译）、Q34（把 batch-level DP 翻成「差分隐私」）、Q40（编指标名）。确定性词面检查只抓到 Q40 一条，标识符闸门也只覆盖这一类。

结论：**编造率 0.025 是下限，不是真值**。v2 修了 precision，recall 在 20 条上是 0/7；`beyond_gold` 是表现最好的口径（κ 0.74），可以继续用。

## 三、落地信号并入拒答：只拦「标识符类」可疑词

几类编造里最硬、最适合确定性检查的是「编出参数名/指标名」：早期 Q24 `SGLANG_DISAGGREGATION_NIXL_BACKEND`、Q25 `SGLANG_CACHE_DIT_ENABLED`、Q01 `PYTORCH_ALLOC_CONF`、Q40 `sglang_request_duration_seconds` / `vLLM_server_uptime`——全带下划线。而 `ungrounded_terms` 平时的命中大多是品牌名（`SGLang` / `vLLM`），拿它们拒答会误杀。

所以把闸门收窄：未落地词里只保留 `is_identifier_like`——含 `_`（环境变量/参数名/函数名）或字母数字混合（如 `FP8`，排除带连字符的 `top-3`）——才拒答「不知道」。落点：

- `eval/run.py`：`grounding_refusal_terms(pred, context)`；`run_eval` 记 `grounding_refused_rate`（分母 40）；
- `eval/config.json`：`grounding_refuse: true`，CLI 用 `--grounding-refuse / --no-grounding-refuse` 开关；
- `app/server.py`：demo 同一道闸门，拒答时返回 `grounding_terms`。

真跑（`--answer api --judge api --name m2-rewrite-grounding-refuse`，检索读缓存）：

| 指标 | 上次（无落地拒答） | 本次（grounding_refuse=true） |
|---|---|---|
| Hit@3 | 0.8500 | 0.8500 |
| 答案 F1 | 0.5620 | 0.5614（采样抖动） |
| 边界拒答 | 10/10 | 10/10 |
| 落地拒答率（/40） | — | **0.00（0/40 触发）** |
| 低置信拒答率 | 0.20 | 0.20 |
| judge 均分 / 编造率 | 3.825 / 0.025 | 3.800 / 0.025 |

0 触发是预期：本套题当前回答里落地可疑的 6 条全是品牌名，标识符检查一条没标。它的定位是**高精度低召回**的硬闸门——只堵「编标识符」这类最硬的编造（Q40 式），不误伤正常回答；堵不住概念性编造（上一节那 7 条）。

## 四、上线：GitHub Pages + Dockerfile，加上几处小修

- **站点**：`site/index.html`（单文件）推到 `gh-pages` 分支（旧版 git 没有 `worktree add --orphan`，用 detached worktree + `checkout --orphan` 建了只含 `index.html` 的孤儿分支）。仓库 Settings → Pages → Deploy from a branch（`gh-pages` / root）开启一次即可。后续更新：`cp site/index.html .gh-pages/index.html && git -C .gh-pages commit && git -C .gh-pages push`。
- **Demo 容器**：新增 `Dockerfile`（python:3.14-slim，与本地 venv 对齐；依赖版本锁定在 `requirements.txt`；`pip install` 默认走 SJTU 国内镜像，torch 走 CPU 源装 `torch==2.16.0+cpu`；COPY `app/`、`eval/run.py`、`eval/config.json`、`corpus/`）、`.dockerignore`（排除 `.env`、`_tmp_*`、`corpus/raw`、语料备份和缓存）、`.env.example`；`app/server.py` 监听地址改环境变量 `HOST` / `PORT`（本地默认 127.0.0.1:8000，容器里 `HOST=0.0.0.0`）。**备注**：写这篇时 Docker Desktop 没开、还没实测；后来（2027-01-03）实际 build 通过（镜像 2.39GB），容器离线挂缓存起服务，`/ask` 正常返回来源与置信分。构建时发现一个小坑：pip 只走 HTTP/1.1，阿里云镜像对 HTTP/1.1 限速到 ~100KB/s，换 SJTU 镜像才快；`corpus/` 不入库，需本地先生成语料再 build。
- **Demo 冒烟测试**：FastAPI `TestClient` 注入假回答验证两道闸门——正常回答原样透传；回答里出现 `FAKE_ENV_VAR`、`FP4` 这类资料里没有的标识符时拒答并返回 `grounding_terms`。真起服务测 `/ask`：问「vLLM 的自动前缀缓存…」，7.8 秒返回答案 + top-3 来源 + 置信分 1.0（检索命中缓存 3ms，生成 5.4s，glm-4-flash 正常）。
- **顺手修的坑**：① `app/server.py` 改成用 `importlib` 按文件路径显式加载 `eval/run.py`，不再依赖 `sys.path`（之前在某些 IDE 配置下报 `No module named 'run'`）；② 目录整理：校准三件套（`calib_20.json` / `calib_20.md` / `calib_score.py`）和 `grounding_check.py` 收进 `eval/`，脚本按自身路径找数据；`.gitignore` 忽略 `_tmp_*` 和 `.gh-pages/`。

## 五、换 bge-m3 embedding：跨语言检索对照，默认配置打平

「改写把跨语言匹配的责任从 retriever 转给了 LLM」是上一篇自己点破的账。那 e5-base 是不是拖后腿的那个？换 BAAI/bge-m3（1024 维，568M 参数，XLM-RoBERTa-large 底座）重测。

**工程账**：huggingface.co 不通、hf-mirror 限速 260KB/s 还卡死，最后从 ModelScope 下齐文件塞进 HF 缓存快照目录；`run.py` 加载模型本来就先试 `local_files_only=True`，所以离线加载正常。重嵌入 12449 个 chunk 在 CPU 上跑了 **10211 秒（约 2.8 小时）**——batch 32 一批平均约 26 秒（波动 24–38 秒），一条 chunk 约 0.8 秒；`corpus/embeddings_meta.json` 自动记成 `BAAI/bge-m3 / 1024`，检索缓存按 embed_model 自动作废重算。

**纯检索对照**（Hit@3，40 道计分题）：

| 组合 | e5（旧切分*） | e5（现切分） | bge-m3（现切分） |
|---|---|---|---|
| vector 纯检索 | 0.3750 | 0.3250 | **0.7750** |
| hybrid（BM25 + 向量） | 0.4750 | 0.4500 | 0.5500 |
| vector + 查询改写 | — | 0.4000 | **0.8250** |
| hybrid + 查询改写（无 rerank） | — | 0.5250 | 0.7750 |
| hybrid + rerank（不改写） | — | 0.6750 | **0.8500** |
| hybrid + rerank + 改写（默认配置） | — | 0.8500 | 0.8500 |

\* e5 的旧切分基线是 re-chunk 之前（17461 chunk）测的；为了公平，临时把 `embeddings.e5-base.bak.npy` 换回去，在同一份现切分上补了整套 e5 对照，跑完再换回 bge-m3。

看得到的苗头：

1. **换 bge-m3 单向量翻倍**：0.325 → 0.775（同切分对照），中文问法直接编码就有跨语言召回，不再全靠改写；
2. **e5 在现切分上普遍比旧切分低一点**（vector 0.375→0.325、hybrid 0.475→0.450）：re-chunk 之后纯检索器基线反而略降，之前和 bge-m3 的对比必须用同切分数字；融合在 e5 上一直是加分（0.325→0.450），到 bge-m3 上反过来（0.775→0.550）——RRF 只看名次，BM25 那一路（裸基线 0.3000）在强向量面前是拖累；
3. **改写对 e5 帮助有限、对 bge-m3 更明显**：e5 hybrid+改写只从 0.450 到 0.525，bge-m3 vector+改写 0.775→0.825；e5 的默认 0.8500 几乎全靠 rerank 撑（hybrid+rerank 不改写就 0.6750；改写在上面再加 0.175）；
4. **bge-m3 的 rerank 也一样有效**：不改写时 hybrid 0.550 → hybrid+rerank **0.8500**（和 e5 默认配置的 0.8500 打平，还少一次改写调用）；
5. **默认配置打平**：hybrid+rerank+改写下 bge-m3 也是 **0.8500**（34/40），连未命中的 6 题都一模一样（Q01/Q02/Q13/Q24/Q26/Q33）——e5 靠改写+rerank 补齐了跨语言短板，强 embedding 在这条链路里没有净增益。

**结论：默认 embedding 保持 e5-base，retriever 也不改。** 三点理由：① 默认配置 0.8500 vs 0.8500 打平；② 置信阈值不可直接迁移——bge-m3（含改写）下边界题 Q03 的置信分 0.94 与计分题 Q40 的 0.93 重叠，`min_rerank_score = 0.93` 要么放跑 Q03 要么误拒 Q40/Q19，换默认就得重新校准；③ 代价翻倍（1024 维、模型约 2.2G vs 1.1G、重嵌入跑了 2.8 小时），净收益却为零。bge-m3 的价值记在这里：单路纯向量 0.775、vector+改写 0.825，以后如果去掉 rerank 或换更轻的链路，它值得再算。

## 复现

```bash
# 20 条 judge 独立复核（读 eval/calib_20.json 里的复核标签，算一致率/kappa）
python eval/calib_score.py

# 词面落地检查小工具（回答里的数字/英文术语回查资料原文）
python eval/grounding_check.py

# 标识符落地拒答（config.json 已开 grounding_refuse: true）
python eval/run.py --answer api --judge api --name m2-rewrite-grounding-refuse

# 换 bge-m3 重嵌入（离线；本机缓存已有模型时 local_files_only 优先）
HF_HUB_OFFLINE=1 python scripts/embed.py --model BAAI/bge-m3 --batch-size 32

# bge-m3 纯检索对照（无 rerank、无改写，秒出）
python eval/run.py --retriever vector --rerank none --rewrite none --name m1-vector-bge-m3
python eval/run.py --retriever hybrid --rerank none --rewrite none --name m1-hybrid-bge-m3

# bge-m3 带 rerank 对照（不改写 / 默认改写；走 CPU，各约 40 分钟）
python eval/run.py --retriever hybrid --rerank BAAI/bge-reranker-v2-m3 --rewrite none --name m2-bge-m3-rerank
python eval/run.py --name m2-bge-m3-rewrite
```

## 能带走什么

1. **判 judge 靠不靠谱，先做小样本复核**：20 条就够暴露「偏宽」——v2 换了口径后 7 条概念性编造全漏（κ 0.00），而 `beyond_gold` 口径 κ 0.74 可用；**编造率这类指标要标明口径和下限**。
2. **AI 复核也要写清楚是 AI**：复核标签不是人工标注，一致性数字只能说明「judge 和复核者分歧多大」，不能冒充 ground truth。
3. **确定性闸门要收窄才有精度**：同样一个 `ungrounded_terms`，全量拒答会被品牌名误杀，只留「标识符类」就变成高精度低召回的安全网——记录 0 触发也是结果，比虚报拦截率诚实。
4. **上线先把「能跑」验证掉**：TestClient 冒烟测两道拒答闸门 + 真起服务测一次 `/ask`；Dockerfile 没构建过就明说没构建过（后来已补 build 实测）。
5. **换更强的向量模型会改变系统的最优点**：bge-m3 让纯向量翻倍，也让 BM25 的融合从帮手变成拖累——每一步变化都要重跑全量对照，不能只换零件不看组合。
