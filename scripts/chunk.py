"""把 corpus/raw 下的 md / mdx 文件切成 chunk，输出 corpus/chunks.jsonl。

每个 chunk 一行：
    {"id": "vllm/docs/design/paged_attention.md#3",
     "source": "vllm/docs/design/paged_attention.md",
     "title": "PagedAttention | Design",
     "text": "..."}

用法：
    python scripts/chunk.py
    python scripts/chunk.py --max-chars 600 --overlap 80
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw"
OUT = ROOT / "corpus" / "chunks.jsonl"

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.S)


def clean_md(text: str) -> str:
    text = FRONTMATTER_RE.sub("", text)
    # 去掉代码块（文档里大量代码对问答没用，删掉减少噪声）
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)
    # 去 html 注释 / 图片 / 链接语法
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    # sglang 文档是 mdx：去 JSX/HTML 标签和 import/export 行
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)
    text = re.sub(r"(?m)^(import|export)\s.*$", "", text)
    return text


def split_paragraphs(text: str):
    """按空行切段落，段落内保留单换行合并为一行。"""
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if block:
            blocks.append(block)
    return blocks


def is_noise(text: str) -> bool:
    """过滤表格分隔行、孤立标签这类没有检索价值的段落。"""
    core = re.sub(r"[\s|:：\-=_*#>`~·.。,，、()（）\[\]]+", "", text)
    if not core:
        return True
    return bool(re.fullmatch(r"(?i)notes?|tips?|提示|注意|说明|备注", core))


def hard_split(text: str, limit: int):
    """无标点的超长文本（表格、列表）：优先在空格处切开。"""
    out = []
    while len(text) > limit:
        cut = text.rfind(" ", limit // 2, limit)
        if cut <= 0:
            cut = limit
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        out.append(text)
    return out


def split_long_paragraph(text: str, limit: int):
    """超长段落按句子边界切成 <= limit 的片段，兜底硬切。"""
    if len(text) <= limit:
        return [text]
    pieces = []
    buf = ""
    for sent in re.split(r"(?<=[。！？!?；;])", text):
        sent = sent.strip()
        if not sent:
            continue
        parts = hard_split(sent, limit) if len(sent) > limit else [sent]
        for part in parts:
            if buf and len(buf) + 1 + len(part) > limit:
                pieces.append(buf)
                buf = part
            else:
                buf = f"{buf} {part}".strip() if buf else part
    if buf:
        pieces.append(buf)
    return pieces


def chunk_file(path: Path, rel: str, max_chars: int, overlap: int):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = clean_md(raw)

    # 按标题分段，记录标题路径
    sections = []  # [(title, [paragraphs])]
    title_parts = []
    cur_title = path.stem
    cur_paras = []

    for line in text.splitlines():
        m = HEADING_RE.match(line.strip())
        if m:
            if cur_paras:
                sections.append((cur_title, cur_paras))
                cur_paras = []
            level = len(m.group(1))
            title_parts = title_parts[: level - 1] + [m.group(2).strip()]
            cur_title = " | ".join(title_parts)
        else:
            cur_paras.append(line)
    if cur_paras:
        sections.append((cur_title, cur_paras))

    # 切长段落时给 overlap 留出空间，保证缓冲后单条 chunk 也不超过 max_chars
    limit = max(1, max_chars - overlap - 1) if overlap else max_chars
    chunks = []
    idx = 0
    for title, lines in sections:
        paras = []
        for p in split_paragraphs("\n".join(lines)):
            if is_noise(p):
                continue
            paras.extend(split_long_paragraph(p, limit))
        if not paras:
            continue
        buf = ""
        for p in paras:
            if buf and len(buf) + len(p) + 1 > max_chars:
                chunks.append({"id": f"{rel}#{idx}", "source": rel, "title": title, "text": buf})
                idx += 1
                buf = buf[-overlap:] if overlap and len(buf) > overlap else ""
            buf = (buf + "\n" + p).strip() if buf else p
        if buf:
            chunks.append({"id": f"{rel}#{idx}", "source": rel, "title": title, "text": buf})
            idx += 1
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=600)
    ap.add_argument("--overlap", type=int, default=80)
    args = ap.parse_args()

    if not RAW.exists():
        raise SystemExit("corpus/raw 不存在，先运行 python scripts/fetch_corpus.py")

    all_chunks = []
    n_files = 0
    doc_files = []
    for repo in sorted(p for p in RAW.iterdir() if p.is_dir()):
        docs = repo / "docs"
        if docs.is_dir():
            doc_files += sorted([*docs.rglob("*.md"), *docs.rglob("*.mdx")])
    for md in doc_files:
        rel = md.relative_to(RAW).as_posix()
        chunks = chunk_file(md, rel, args.max_chars, args.overlap)
        all_chunks.extend(chunks)
        n_files += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [len(c["text"]) for c in all_chunks]
    avg = sum(sizes) / len(sizes) if sizes else 0
    print(f"文件 {n_files} 个 -> chunk {len(all_chunks)} 个，平均 {avg:.0f} 字符")
    print(f"输出：{OUT}")


if __name__ == "__main__":
    main()
