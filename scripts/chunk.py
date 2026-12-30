"""把 corpus/raw 下的 md / mdx 文件切成 chunk，输出 corpus/chunks.jsonl 与 corpus/parents.jsonl。

结构感知切分：
- 逐行状态机：代码围栏（``` / ~~~）里的 # 不当作标题；
- 原子块：code（原样保留）、table（保留行结构，超长按行拆并重复表头）、
  paragraph（清洗链接/HTML/注释后按中英文句子边界拆）；
- 长度按 embed 模型的 tokenizer 计（--max-tokens 默认 400，e5 上限 512 留出 title 余量）；
- overlap（--overlap-tokens 默认 50）按完整句子回退，不切在词中间；
- 过小的小节（< --min-section-tokens）并入相邻同父标题的小节；
- 每个 chunk 带 parent（父节 id）和 line（原文起始行号）；父节全文写入 parents.jsonl，
  供“小切检索、大切作答”。

chunk 一行：
    {"id": "vllm/docs/design/paged_attention.md#3", "source": ..., "title": ...,
     "text": ..., "line": 42, "parent": "vllm/docs/design/paged_attention.md#sec2"}
父节一行：
    {"id": "vllm/docs/design/paged_attention.md#sec2", "source": ..., "title": ...,
     "text": ..., "line": 12}

用法：
    python scripts/chunk.py
    python scripts/chunk.py --max-tokens 300 --overlap-tokens 50 --min-section-tokens 40
"""
import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw"
OUT = ROOT / "corpus" / "chunks.jsonl"
PARENTS_OUT = ROOT / "corpus" / "parents.jsonl"

TOKENIZER_NAME = "intfloat/multilingual-e5-base"

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
SENT_BOUNDARY_RE = re.compile(r"(?<=[。！？；])|(?<=[.!?;])\s+|\n+")

_tok = None
_tok_cache = {}


def load_tokenizer(name=TOKENIZER_NAME):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:  # 本地没有缓存才联网下载
        return AutoTokenizer.from_pretrained(name)


def token_len(text: str) -> int:
    n = _tok_cache.get(text)
    if n is None:
        n = len(_tok.encode(text, add_special_tokens=False))
        _tok_cache[text] = n
    return n


ENTITY_SEMI_RE = re.compile(r"&([A-Za-z#0-9]+);")


def split_sentences(text: str):
    # &lt; / &gt; 这类 HTML 实体末尾的分号不能当句子边界
    protected = ENTITY_SEMI_RE.sub(lambda m: f"&{m.group(1)}\x00", text)
    return [s.strip().replace("\x00", ";") for s in SENT_BOUNDARY_RE.split(protected) if s.strip()]


# ---------- 清洗（只作用于非代码块） ----------

def clean_text(s: str) -> str:
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"</?[A-Za-z][^>]*>", " ", s)
    s = re.sub(r"(?m)^(import|export)\s.*$", "", s)
    return s


def is_noise(text: str) -> bool:
    """过滤纯符号/孤立提示词这类没有检索价值的段落。"""
    core = re.sub(r"[\s|:：\-=_*#>`~·.。,，、()（）\[\]]+", "", text)
    if not core:
        return True
    return bool(re.fullmatch(r"(?i)notes?|tips?|提示|注意|说明|备注", core))


# ---------- 解析：状态机产出 heading / code / raw 事件 ----------

def extract_frontmatter(raw: str):
    """剥离 frontmatter，返回 (正文, 文档标题, 行号偏移)。"""
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return raw, None, 0
    title = None
    for line in m.group(1).splitlines():
        mm = re.match(r"^title:\s*(.+?)\s*$", line)
        if mm:
            title = mm.group(1).strip().strip("\"'")
            break
    return raw[m.end():], title, raw[: m.end()].count("\n")


def is_fence_close(line: str, opener: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) >= len(opener) and set(s) == {opener[0]}


def is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and len(s) > 1


def is_table_sep(line: str) -> bool:
    s = line.strip()
    return bool(s) and "-" in s and "|" in s and set(s) <= set("|-: ")


def parse_events(body: str, offset: int):
    """逐行扫描，返回事件流：("heading", level, title, line) / ("code", text, line) / ("raw", text, line)。"""
    events = []
    lines = body.splitlines()
    para = []  # [(line_text, lineno)]

    def flush_para():
        nonlocal para
        if para:
            events.append(("raw", "\n".join(t for t, _ in para), para[0][1]))
            para = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        lineno = offset + i + 1
        fm = FENCE_RE.match(line)
        if fm:
            flush_para()
            opener = fm.group(2)
            start = lineno
            code_lines = []
            i += 1
            while i < n and not is_fence_close(lines[i], opener):
                code_lines.append(lines[i])
                i += 1
            i += 1  # 跳过收尾围栏
            if any(l.strip() for l in code_lines):
                events.append(("code", "\n".join(code_lines), start))
            continue
        hm = HEADING_RE.match(line.strip())
        if hm:
            flush_para()
            events.append(("heading", len(hm.group(1)), clean_text(hm.group(2)).strip(), lineno))
            i += 1
            continue
        if not line.strip():
            flush_para()
            i += 1
            continue
        para.append((line, lineno))
        i += 1
    flush_para()
    return events


def make_block(kind: str, text: str, line: int):
    """把事件规整成原子块 (kind, text, line)：code / table / para；噪声块返回 None。"""
    if kind == "code":
        t = text.rstrip()
        return ("code", t, line) if t.strip() else None
    lines = [l for l in text.split("\n") if l.strip()]
    tbl = [l for l in lines if is_table_row(l)]
    if len(lines) >= 2 and len(tbl) == len(lines):
        return ("table", "\n".join(clean_text(l).strip() for l in lines), line)
    t = clean_text(" ".join(l.strip() for l in lines))
    t = re.sub(r"[ \t]+", " ", t).strip()
    if not t or is_noise(t):
        return None
    return ("para", t, line)


# ---------- 超长块拆分（<= limit token） ----------

def token_slice(text: str, limit: int):
    """超长且无空白的文本按 token 硬切（兜底），保证每段 <= limit；按字符偏移切原文本，不改动字符。"""
    enc = _tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    out = []
    i, n = 0, len(offs)
    while i < n:
        j = min(i + limit, n)
        piece = ""
        while j > i:
            piece = text[offs[i][0]:offs[j - 1][1]].strip()
            if piece and token_len(piece) <= limit:
                break
            piece = ""
            j -= 1
        if not piece:
            i += 1
            continue
        out.append(piece)
        i = j
    return out


def split_words(sent: str, limit: int):
    parts = []
    wbuf = ""
    for w in sent.split():
        if token_len(w) > limit:
            if wbuf:
                parts.append(wbuf)
                wbuf = ""
            parts.extend(token_slice(w, limit))
            continue
        cand = f"{wbuf} {w}".strip() if wbuf else w
        if wbuf and token_len(cand) > limit:
            parts.append(wbuf)
            wbuf = w
        else:
            wbuf = cand
    if wbuf:
        parts.append(wbuf)
    return parts


def split_para(text: str, limit: int):
    if token_len(text) <= limit:
        return [text]
    pieces = []
    buf = ""
    for sent in split_sentences(text):
        parts = [sent] if token_len(sent) <= limit else split_words(sent, limit)
        for part in parts:
            cand = f"{buf} {part}".strip() if buf else part
            if buf and token_len(cand) > limit:
                pieces.append(buf)
                buf = part
            else:
                buf = cand
    if buf:
        pieces.append(buf)
    return pieces


def split_code(text: str, limit: int):
    if token_len(text) <= limit:
        return [text]
    pieces = []
    buf = []
    for line in text.split("\n"):
        if token_len(line) > limit:
            if buf:
                pieces.append("\n".join(buf))
                buf = []
            pieces.extend(split_words(line, limit))
            continue
        cand = "\n".join(buf + [line])
        if buf and token_len(cand) > limit:
            pieces.append("\n".join(buf))
            buf = [line]
        else:
            buf.append(line)
    if buf:
        pieces.append("\n".join(buf))
    return [p for p in pieces if p.strip()]


def split_table(text: str, limit: int):
    if token_len(text) <= limit:
        return [text]
    lines = text.split("\n")
    if len(lines) >= 2 and is_table_sep(lines[1]):
        header, data = lines[:2], lines[2:]
    else:
        header, data = lines[:1], lines[1:]
    head = "\n".join(header)
    if token_len(head) + 2 >= limit:  # 表头自身放不下，退化成按行拆
        return split_code(text, limit)
    pieces = []
    buf = []

    def flush():
        nonlocal buf
        if buf:
            pieces.append(head + "\n" + "\n".join(buf))
            buf = []

    for row in data:
        if token_len(head + "\n" + row) > limit:
            flush()
            for sub in token_slice(row, limit - token_len(head) - 2):
                pieces.append(head + "\n" + sub)
            continue
        cand = head + "\n" + "\n".join(buf + [row])
        if buf and token_len(cand) > limit:
            flush()
        buf.append(row)
    flush()
    return pieces


def split_block(kind: str, text: str, line: int, limit: int):
    if kind == "code":
        return [(kind, p, line) for p in split_code(text, limit)]
    if kind == "table":
        return [(kind, p, line) for p in split_table(text, limit)]
    return [(kind, p, line) for p in split_para(text, limit)]


# ---------- overlap：按完整句子回退 ----------

def tail_overlap(buf: str, overlap_tokens: int):
    if overlap_tokens <= 0:
        return ""
    lines = [l for l in buf.split("\n") if l.strip()]
    if lines and is_table_row(lines[-1]):
        out = []
        total = 0
        for ln in reversed(lines):
            if not is_table_row(ln):
                break
            tl = token_len(ln)
            if total + tl + (len(out) if out else 0) > overlap_tokens:
                break
            out.append(ln)
            total += tl + 1
        return "\n".join(reversed(out))
    out = []
    total = 0
    for s in reversed(split_sentences(buf)):
        ts = token_len(s)
        if total + ts + (1 if out else 0) > overlap_tokens:
            break
        out.append(s)
        total += ts + 1
    if out:
        return " ".join(reversed(out))
    # 最后一句就超长：退到行/词边界，不切在词中间（不经 decode，避免字符被规范化）
    lines = [l.strip() for l in buf.split("\n") if l.strip()]
    if not lines:
        return ""
    line = lines[-1]
    if token_len(line) <= overlap_tokens:
        return line
    if is_table_row(line):
        return ""  # 不在表格行中间切尾巴
    out = []
    total = 0
    for w in reversed(line.split()):
        tw = token_len(w)
        if total + tw + (1 if out else 0) > overlap_tokens:
            break
        out.append(w)
        total += tw + 1
    return " ".join(reversed(out))


# ---------- 小节合并 ----------

def section_leaf(sec, doc_title, stem):
    return sec["stack"][-1] if sec["stack"] else (doc_title or stem)


def merge_sections(a, b, doc_title, stem):
    """把 b 的块追加到 a 后面，标题叶合并为 “a / b”。"""
    la = section_leaf(a, doc_title, stem)
    lb = section_leaf(b, doc_title, stem)
    a["blocks"] = a["blocks"] + b["blocks"]
    a["stack"] = a["stack"][:-1] + [f"{la} / {lb}"]
    return a


# ---------- 主切分 ----------

def chunk_file(path: Path, rel: str, max_tokens: int, overlap_tokens: int, min_section_tokens: int, stats: dict):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    body, fm_title, offset = extract_frontmatter(raw)
    doc_title = fm_title
    stem = path.stem
    events = parse_events(body, offset)

    # 按标题组 section
    sections = []
    stack = []
    cur = {"stack": [], "blocks": []}
    for ev in events:
        if ev[0] == "heading":
            _, level, htitle, _line = ev
            if cur["blocks"]:
                sections.append(cur)
            stack = stack[: level - 1] + [htitle]
            cur = {"stack": stack[:], "blocks": []}
        else:
            kind, text, line = ev
            blk = make_block(kind, text, line)
            if blk:
                cur["blocks"].append(blk)
    if cur["blocks"]:
        sections.append(cur)

    # 小节合并：过小的节并入相邻同父标题的节
    def small(sec):
        return token_len("\n\n".join(b[1] for b in sec["blocks"])) < min_section_tokens

    merged = []
    i = 0
    while i < len(sections):
        sec = sections[i]
        if small(sec) and i + 1 < len(sections) and sections[i + 1]["stack"][:-1] == sec["stack"][:-1]:
            sections[i + 1] = merge_sections(sec, sections[i + 1], doc_title, stem)
            stats["merged"] += 1
            i += 1
            continue
        if small(sec) and merged and merged[-1]["stack"][:-1] == sec["stack"][:-1]:
            merged[-1] = merge_sections(merged[-1], sec, doc_title, stem)
            stats["merged"] += 1
            i += 1
            continue
        merged.append(sec)
        i += 1

    chunks, parents = [], []
    idx = 0
    for k, sec in enumerate(merged):
        parts = ([doc_title] if doc_title else []) + sec["stack"]
        title = " | ".join(parts or [stem])
        pid = f"{rel}#sec{k}"
        parents.append({
            "id": pid,
            "source": rel,
            "title": title,
            "text": "\n\n".join(b[1] for b in sec["blocks"]),
            "line": sec["blocks"][0][2],
        })

        pieces = []
        for kind, text, line in sec["blocks"]:
            if kind == "code":
                stats["code_blocks"] += 1
            elif kind == "table":
                stats["table_blocks"] += 1
            pieces.extend(split_block(kind, text, line, max_tokens))

        buf_parts = []
        buf_line = 0
        started = False

        def flush(carry):
            nonlocal buf_parts, buf_line, started, idx
            if not buf_parts or not started:  # 只有 overlap 尾巴、没有真实内容时不吐 chunk
                return
            text = "\n\n".join(buf_parts)
            chunks.append({
                "id": f"{rel}#{idx}",
                "source": rel,
                "title": title,
                "text": text,
                "line": buf_line,
                "parent": pid,
            })
            idx += 1
            tail = tail_overlap(text, overlap_tokens) if carry else ""
            buf_parts = [tail] if tail else []
            started = False

        for kind, text, line in pieces:
            if started and token_len("\n\n".join(buf_parts + [text])) > max_tokens:
                flush(carry=True)
            if buf_parts and token_len("\n\n".join(buf_parts + [text])) > max_tokens:
                buf_parts = []  # overlap 尾巴 + 新块放不下：丢掉尾巴
            if not started:
                buf_line = line
                started = True
            buf_parts.append(text)
        flush(carry=False)

    return chunks, parents


def main():
    global _tok
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--overlap-tokens", type=int, default=50)
    ap.add_argument("--min-section-tokens", type=int, default=40)
    ap.add_argument("--tokenizer", default=TOKENIZER_NAME)
    args = ap.parse_args()

    if not RAW.exists():
        raise SystemExit("corpus/raw 不存在，先运行 python scripts/fetch_corpus.py")

    _tok = load_tokenizer(args.tokenizer)

    all_chunks, all_parents = [], []
    n_files = 0
    doc_files = []
    for repo in sorted(p for p in RAW.iterdir() if p.is_dir()):
        docs = repo / "docs"
        if docs.is_dir():
            doc_files += sorted([*docs.rglob("*.md"), *docs.rglob("*.mdx")])
    stats = {"code_blocks": 0, "table_blocks": 0, "merged": 0}
    for md in doc_files:
        rel = md.relative_to(RAW).as_posix()
        chunks, parents = chunk_file(md, rel, args.max_tokens, args.overlap_tokens, args.min_section_tokens, stats)
        all_chunks.extend(chunks)
        all_parents.extend(parents)
        n_files += 1

    with OUT.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with PARENTS_OUT.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    sizes = [token_len(c["text"]) for c in all_chunks]
    avg = sum(sizes) / len(sizes) if sizes else 0
    lower_start = sum(1 for c in all_chunks if re.match(r"[a-z]", c["text"]))
    over = sum(1 for s in sizes if s > args.max_tokens)
    print(
        f"文件 {n_files} 个 -> chunk {len(all_chunks)} 个，父节 {len(all_parents)} 个；"
        f"平均 {avg:.0f} token，最长 {max(sizes) if sizes else 0} token（超限 {over} 条）"
    )
    print(
        f"保留代码块 {stats['code_blocks']} 个、表格 {stats['table_blocks']} 个，"
        f"合并小节 {stats['merged']} 次；小写字母开头的 chunk {lower_start} 条"
    )
    print(f"输出：{OUT}")
    print(f"输出：{PARENTS_OUT}")


if __name__ == "__main__":
    main()
