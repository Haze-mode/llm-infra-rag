"""抓语料：浅克隆 vLLM / SGLang 仓库（切 chunk 只用其中的 docs 目录）。

国内直连 GitHub 慢且不稳，优先走 GitCode 镜像，失败再回退 GitHub 源站。

用法：
    python scripts/fetch_corpus.py              # 两个都抓
    python scripts/fetch_corpus.py --only vllm  # 只抓一个
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "corpus" / "raw"

REPOS = {
    "vllm": {
        "docs": "docs",
        "urls": [
            "https://gitcode.com/gh_mirrors/vl/vllm.git",
            "https://github.com/vllm-project/vllm.git",
        ],
    },
    "sglang": {
        "docs": "docs",
        "urls": [
            "https://gitcode.com/gh_mirrors/sg/sglang.git",
            "https://github.com/sgl-project/sglang.git",
        ],
    },
}

# Windows 下老版本 git（如 2.23）默认 OpenSSL 后端连 GitHub 会握手失败，改用 schannel
GIT = ["git", "-c", "http.sslBackend=schannel", "-c", "http.schannelCheckRevoke=false"]

DOC_GLOBS = ("*.md", "*.mdx")


def iter_doc_files(docs: Path):
    return [p for g in DOC_GLOBS for p in docs.rglob(g)]


def clone_repo(urls, dest: Path, docs_rel: str):
    docs = dest / docs_rel
    if (dest / ".git").exists() and docs.is_dir() and iter_doc_files(docs):
        print(f"[跳过] {dest} 已存在")
        return
    if dest.exists():
        shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        print(f"[clone] {url} -> {dest}")
        r = subprocess.run(GIT + ["clone", "--depth", "1", "--single-branch", url, str(dest)])
        if r.returncode == 0:
            return
        print(f"[失败] {url}，换下一个地址")
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
    raise SystemExit(f"[失败] 所有地址都克隆失败: {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(REPOS), default=None)
    args = ap.parse_args()

    keys = [args.only] if args.only else list(REPOS)
    for key in keys:
        clone_repo(REPOS[key]["urls"], RAW / key, REPOS[key]["docs"])

    for key in keys:
        docs = RAW / key / REPOS[key]["docs"]
        files = iter_doc_files(docs)
        n_md = sum(1 for p in files if p.suffix == ".md")
        n_mdx = len(files) - n_md
        print(f"{key}: {len(files)} 个文档（md {n_md} + mdx {n_mdx}）")


if __name__ == "__main__":
    sys.exit(main())
