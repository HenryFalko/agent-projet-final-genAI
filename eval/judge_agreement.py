"""Accord juge LLM / relecture humaine : uv run python eval/judge_agreement.py"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

E = Path(__file__).parent
res = {r["id"]: r for r in map(json.loads, (E / "results.jsonl").read_text("utf-8").splitlines())}
man = {m["id"]: m for m in map(json.loads, (E / "manual_review.jsonl").read_text("utf-8").splitlines())}
rows = [(res[i], man[i]) for i in res if i in man]
cats = sorted({r["category"] for r, _ in rows})
out = {"n": len(rows),
       "human_correctness": round(st.mean(m["human_score"] for _, m in rows), 3),
       "judge_correctness": round(st.mean(r["eval"]["correct"] for r, _ in rows), 3),
       "exact_agreement": round(st.mean(float(r["eval"]["correct"] == m["human_score"]) for r, m in rows), 3),
       "judge_lower": sum(r["eval"]["correct"] < m["human_score"] for r, m in rows),
       "judge_higher": sum(r["eval"]["correct"] > m["human_score"] for r, m in rows),
       "by_category_human": {c: round(st.mean(m["human_score"] for r, m in rows if r["category"] == c), 3) for c in cats},
       "error_types": dict(Counter(m["error_type"] for _, m in rows if m["error_type"]).most_common())}
(E / "judge_agreement.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
