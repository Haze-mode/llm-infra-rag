"""最简单的落地检查：回答里的数字和英文术语，逐个回查资料原文。

用法：python eval/grounding_check.py [items.json]
默认读同目录的 calib_20.json（每条需有 pred / context，可选 new_judge）。
标出「回答里出现了、资料里找不到」的词，作为 judge 之外的二手参考。
"""
import io
import json
import re
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

STOP = set(
    "the and for with that this from are was were will can not use used using into "
    "when then than its has have had how what which their there they them also more "
    "most such only other some over very each both between under about after before "
    "while where your you".split()
)


def missing_terms(pred: str, context: str):
    ctx = context.lower()
    out = []
    for tok in re.findall(r"\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_\-]{2,}", pred):
        t = tok.lower().strip("-_")
        if t in STOP or (t.isalpha() and len(t) < 3):
            continue
        if t.replace(".", "").isdigit() and len(t) < 2:
            continue
        if t in ctx:
            continue
        if t.isalpha() and ((t + "s") in ctx or (t.endswith("s") and t[:-1] in ctx)):
            continue
        out.append(tok)
    return sorted(set(out))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "calib_20.json")
    items = json.load(open(path, encoding="utf-8"))
    flagged = 0
    print(f"落地检查：{path}（{len(items)} 条）——回答里出现、资料里找不到的数字/英文术语\n")
    for it in items:
        miss = missing_terms(it["pred"], it["context"])
        j = (it.get("new_judge") or {}).get("hallucination")
        if miss:
            flagged += 1
            print(f"{it['qid']}  judge编造={j}  可疑 {len(miss)} 个: {', '.join(miss[:10])}")
    j_n = sum(1 for it in items if (it.get("new_judge") or {}).get("hallucination"))
    print(f"\n落地检查标出 {flagged}/{len(items)} 条；judge 判编造 {j_n}/{len(items)} 条")


if __name__ == "__main__":
    main()
