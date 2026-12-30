# 别急着上向量库：我先给 RAG 造了把尺子，结果它先给了我 5 个 0 分

> 语料 703 篇文档、17461 个 chunk；评测集 50 道题；BM25 + jieba 基线 Hit@3 = 0.3250（13/40）。这篇记录最前面那一段：语料从哪来、切片怎么做、题怎么出、指标怎么定，以及评测链路自己先翻的一次车。

我想给自己做一个查 vLLM / SGLang 文档的问答工具。动手之前先给自己立了条规矩：先搭一套能重复跑、能前后对比的评测，再谈优化。不然每改一次，只能靠感觉说“好像变好了”。

## 为什么不直接用公开数据集

公开 QA 数据集问的几乎都是通用知识，而我要问的是 vLLM 的 KV Cache 怎么管理显存碎片、vLLM 的 Automatic Prefix Caching 和 SGLang 的 RadixAttention 差在哪——答案只在这两个项目的文档里，有些还得两个框架对着看。没有现成的题，只能自己造。

## 语料：703 篇文档，17461 个 chunk

两个仓库都不小，但我只要文档：`--depth 1 --single-branch` 浅克隆，只读 `docs/` 目录。脚本里配了两个地址，先走 GitCode 镜像、失败了再回退 GitHub 源站（国内直连 GitHub 又慢又容易断）。

文档格式还不一样：vLLM 是 md，SGLang 是 mdx（混着 JSX 和 import/export）。切片前得先洗一遍，因为代码块、表格分隔线、JSX 标签对问答没有价值，进了索引只会稀释词表：

````python
def clean_md(text: str) -> str:
    text = FRONTMATTER_RE.sub("", text)
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)       # 代码块
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)        # html 注释
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)          # 图片
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)       # 链接留文字
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)             # JSX/HTML 标签
    text = re.sub(r"(?m)^(import|export)\s.*$", "", text)
    return text
````

之后按标题分段（标题路径拼进 chunk 的 title），段落按空行切，清洗完只剩下表格线或孤零零一个 “Note”/“Tip” 的段落直接丢掉。最终 703 篇文档 → 17461 个 chunk，平均 397 字符，单条上限 600。

写切片时踩了两个小坑：

**其一，overlap 得事先从上限里扣掉。** 常见写法是“先切到 600，再往下一块头部塞 80 字上文”，结果每块都 680，上限形同虚设。我改成先让出额度：`limit = max_chars - overlap - 1`。

**其二，表格、列表这种没标点的文本**按句号切不动，得有兜底：在空格处找切口硬切，找不到就按上限断。

还有一个后来让我吃了大亏的设计：chunk id 是 `文件路径#序号`，比如 `vllm/docs/design/paged_attention.md#3`。省事，但序号和切片参数死死绑定——参数一改，所有 id 都变。先记住这一点。

## 出题：25 事实 / 15 对比 / 10 边界

50 道题分三类：

| 类型 | 数量 | 说明 | 参与 Hit@K |
|---|---|---|---|
| fact | 25 | 事实问答，答案在单个/少数 chunk | 是 |
| compare | 15 | 对比两个机制或两个来源 | 是 |
| boundary | 10 | 文档里没有的信息，应回答「不知道」 | 否 |

每题就五个字段：`id`、`type`、`question`、`gold_answer`、`gold_chunk_ids`。

boundary 题不参与 Hit@K——检索器再强也检不出不存在的信息，算进去只会污染指标；它单独对应一个“边界拒答率”，等做生成评测才用得上。真实的 RAG 最危险的失败不是答错，而是自信地编一个数，所以专门留了 10 道这种题，比如“vLLM 项目 2026 年 12 月的 GitHub star 数是多少”。

另外所有题都用中文问（夹带技术术语），语料是英文——因为我自己平时就是这么问的。这个决定后面把 BM25 打得很惨。

## 指标：把定义说清楚

Hit@K 的判定是：任一 gold chunk 出现在 top-K 里就算命中。是 `any` 而不是 `all`——对比题有多个 gold，检到其中一个就提供了回答所需的部分依据：

```python
if qtype != "boundary":
    hit_total += 1
    if any(g in ret_ids for g in gold_ids):
        hit_ok += 1
```

生成质量留了三个指标：字符级 F1（不引额外依赖，中文换个语序字还是那些字，比词级 F1 宽容）、judge 0–5 分、编造率。后两个让 LLM 评审只吐 JSON，`score` 和 `hallucination` 拆成两个字段——一个回答可以“一半对一半编”，这两件事必须分开统计。

每次评测往 `history.jsonl` 追加一行，终端末尾自动打“上次 vs 本次”对比表。改动有没有用，一眼可见。

## 第一次跑：连续 5 次 0.0000

BM25 基线最省事，几十行代码离线就能跑。但打开 `history.jsonl`，开头五行是这样的：

```
{"name": "bm25-top3-none", "hit_at_k": 0.0}
{"name": "bm25-top3-none", "hit_at_k": 0.0}
{"name": "m0-bm25-baseline", "hit_at_k": 0.0}
{"name": "bm25-top3-none", "hit_at_k": 0.0}
{"name": "m0-bm25-baseline", "hit_at_k": 0.0}
{"name": "m0-bm25-baseline", "hit_at_k": 0.325}
```

连续 5 次精确的 0.0000。第一反应是 BM25 太烂，差点直接去装向量模型。但这个 0 太干净了——40 道题，哪怕检索器是瞎选，也总该偶尔撞上一两道；五次全是 0，更像是分数根本没算对。

于是把火力从检索器转到评测链路上，很快撞上前面埋的那颗雷：`gold_chunk_ids` 是按序号引用的，而我中途调过 `max_chars` 和 `overlap`，重新切片后所有 id 全错位了，评测集里标的 gold 指向的已经不是原来的内容。修正后重跑——第六行，0.3250。

教训一句话：评测链路本身也要被测。现在我会在动手前花两分钟自检：用 `--search` 拿关键词反查 chunk id，确认 gold 确实指向预期文档。

## 32.5% 该怎么读

链路修好后是 13/40。把命中的题和失手的题摆一起看，规律很直白：

- 题目里带 PagedAttention、KV Cache、RadixAttention 这类英文术语的，容易中——查询词和英文文档共用词表；
- 纯中文表述的基本全灭。“显存分页管理”和 “PagedAttention” 在 BM25 眼里毫无关系。

这不是调参能解决的问题，是词表断层：字面匹配跨不过中英文。所以 0.3250 不该读成“BM25 很差”，而是“在这份语料 + 这种提问语言下，字面检索的上限就在这里”。下一阶段的目标也就明确了：跨语言语义检索。

## 复现

```
python scripts/fetch_corpus.py    # 浅克隆两个仓库，只取 docs/
python scripts/chunk.py           # 703 篇 -> 17461 个 chunk
python eval/run.py --retriever bm25 --rerank none --topk 3 --name m0-bm25-baseline
python eval/run.py --search "PagedAttention"   # 写题时反查 chunk id
```

纯 CPU、几条命令、不需要 API key。

## 后来的事

这篇的主线只到 M0。后面按“每次只改一个变量”继续跑：向量检索换上 multilingual-e5-base（0.3750）→ 和 BM25 做 RRF 混合（0.4750）→ 混合 top-50 用 bge-reranker-v2-m3 重排（0.6000）。完整的实验记录——包括“向量检索一分没涨”的翻盘和“50 分钟评测压到 0.26 秒”的缓存改造——在另一篇：[《从 BM25 到 Rerank：我用 50 道题把 RAG 检索 Hit@3 从 32.5% 做到 60%》](https://juejin.cn/post/7724567228179775538)。代码在 [github.com/Haze-mode/llm-infra-rag](https://github.com/Haze-mode/llm-infra-rag)。

如果只能留一句结论：没有可信的评测集，你只能在 demo 里挑几个问得顺的例子截图。先造尺子，再上向量库。
