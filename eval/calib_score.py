"""算校准一致率：填完 calib_20.json 的 human_halluc / human_beyond 后运行（同目录）。"""
import json, sys, io
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

_JSON = Path(__file__).resolve().parent / "calib_20.json"
d = json.load(open(_JSON, encoding="utf-8"))
labeled = [x for x in d if x.get("human_halluc") is not None]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


print(f"已标注 {len(labeled)}/{len(d)} 条")
if not labeled:
    print("还没有复核标注：在 eval/calib_20.json 每条填 human_halluc / human_beyond 为 true/false")
    sys.exit(0)

h = [bool(x["human_halluc"]) for x in labeled]
old = [bool((x["old_judge"] or {}).get("hallucination")) for x in labeled]
new = [bool((x["new_judge"] or {}).get("hallucination")) for x in labeled]
for name, pred in (("旧 judge（无资料）", old), ("新 judge（带资料）", new)):
    po, k = kappa(pred, h)
    print(f"{name} vs 复核：一致率 {po:.2f}（{sum(x == y for x, y in zip(pred, h))}/{len(h)}），kappa {k:.2f}，判真 {sum(pred)} 条（复核 {sum(h)} 条）")

human_b = [bool(x["human_beyond"]) for x in labeled if x.get("human_beyond") is not None]
new_b = [bool((x["new_judge"] or {}).get("beyond_gold")) for x in labeled if x.get("human_beyond") is not None]
if human_b:
    po, k = kappa(new_b, human_b)
    print(f"新 judge beyond_gold vs 复核：一致率 {po:.2f}（{sum(x == y for x, y in zip(new_b, human_b))}/{len(human_b)}），kappa {k:.2f}")

print("\n不一致明细（编造）：")
for x, o, n, hh in zip(labeled, old, new, h):
    if o != hh or n != hh:
        print(f"  {x['qid']}: 复核={hh} 旧={o} 新={n}")
