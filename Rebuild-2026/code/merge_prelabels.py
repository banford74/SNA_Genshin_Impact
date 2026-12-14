"""merge_prelabels.py — 合并 LLM 预标分片（prelabels_out/chunk_*.jsonl）为 prelabels.json

用法：python merge_prelabels.py
输出：paper/annotation/prelabels.json  {"coder":"prelabel-llm","items":{cid:rec},...}
"""
import glob
import io
import json
import os

BASE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace"
ANN = BASE + r"\paper\annotation"
OUT = ANN + r"\prelabels.json"
DATA = ANN + r"\online\data.json"


def main():
    items = json.load(io.open(DATA, encoding="utf-8"))
    want = {it["cid"] for it in items}
    merged, bad = {}, []
    for f in sorted(glob.glob(os.path.join(ANN, "prelabels_out", "chunk_*.jsonl"))):
        for line in io.open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                bad.append((f, line[:80]))
                continue
            cid = str(r.get("cid", ""))
            if cid not in want:
                bad.append((f, "unknown cid " + cid))
                continue
            s = r.get("sentiment", "")
            if s not in ("positive", "neutral", "negative"):
                bad.append((f, "bad sentiment " + repr(s)))
                continue
            emo = [e for e in (r.get("emotions") or [])
                   if e in {"anger", "anticipation", "disgust", "fear", "joy",
                            "sadness", "surprise", "trust"}]
            merged[cid] = {"sentiment": s, "emotions": emo[:3],
                           "confidence": int(r.get("confidence") or 2),
                           "note": str(r.get("note") or "")[:120],
                           "model": "llm-prelabel"}

    missing = want - set(merged)
    obj = {"coder": "prelabel-llm",
           "model": "harness-subagents",
           "generatedAt": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
           "items": merged}
    json.dump(obj, io.open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    # 审核用：coder 与页面选的标注员一致，导入时不弹切换确认
    for coder in ("coder1", "coder2"):
        rev = dict(obj, coder=coder)
        p = ANN + rf"\prelabels_review_{coder}.json"
        json.dump(rev, io.open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print("wrote", p)
    from collections import Counter
    cnt = Counter(v["sentiment"] for v in merged.values())
    print(f"{OUT}\nlabeled={len(merged)}/{len(want)} missing={len(missing)} bad={len(bad)}")
    print("sentiment:", dict(cnt))
    if missing:
        print("missing sample:", sorted(missing)[:10])
    if bad:
        print("bad sample:", bad[:10])


if __name__ == "__main__":
    main()
