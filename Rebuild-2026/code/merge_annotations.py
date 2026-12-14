"""merge_annotations.py — 把导出的标注 JSON（预标/人工）合并进 sample600.csv

用法：
  python merge_annotations.py 导出1.json 导出2.json --out paper/annotation/sample600_filled.csv
未提供导出文件时，默认用 paper/annotation/prelabels.json（预标）。

输出 CSV 列在 sample600.csv 基础上增加：
  label_sentiment / label_emotion（逗号） / label_confidence / label_confident / label_note
  coder（来自导出文件） / source（prelabel|export:<文件名>）
"""
import argparse
import csv
import io
import json
import os

BASE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace"
ANN = BASE + r"\paper\annotation"


def load(path):
    obj = json.load(io.open(path, encoding="utf-8"))
    coder = obj.get("coder", "prelabel")
    items = obj.get("items", obj)  # 兼容两种结构
    return coder, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default=os.path.join(ANN, "sample600_filled.csv"))
    args = ap.parse_args()

    files = args.files or [os.path.join(ANN, "prelabels.json")]
    merged, coders = {}, []
    for f in files:
        coder, items = load(f)
        coders.append(coder)
        for cid, rec in items.items():
            if not isinstance(rec, dict) or not rec.get("sentiment"):
                continue
            merged.setdefault(cid, []).append((coder, rec, os.path.basename(f)))

    with io.open(os.path.join(ANN, "sample600.csv"), encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    out_rows, missing, conflicts = [], 0, 0
    for r in rows:
        cid = f"{r['part']}/{r['pid']}"
        cand = merged.get(cid, [])
        if not cand:
            missing += 1
            out_rows.append(dict(r, label_sentiment="", label_emotion="", label_confidence="",
                                 label_confident="", label_note="", coder="", source=""))
            continue
        sent = {c[1]["sentiment"] for c in cand}
        if len(sent) > 1:
            conflicts += 1
        coder, rec, src = cand[0]
        out_rows.append(dict(r,
                             label_sentiment=rec.get("sentiment", ""),
                             label_emotion=",".join(rec.get("emotions") or []),
                             label_confidence=rec.get("confidence", ""),
                             label_confident="" if rec.get("confident") is None else int(bool(rec.get("confident"))),
                             label_note=(rec.get("note") or "")[:300],
                             coder=coder, source=src))

    with io.open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print(f"rows={len(out_rows)} labeled={len(out_rows)-missing} missing={missing} "
          f"coder_conflicts={conflicts} coders={coders}")
    print("out:", args.out)


if __name__ == "__main__":
    main()
