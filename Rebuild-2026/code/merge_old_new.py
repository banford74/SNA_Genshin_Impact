# -*- coding: utf-8 -*-
"""
merge_old_new.py — 旧语料(≤2024-03-12) + 新补爬(>2024-03-12) 合并，再按区域关键词聚合

用法: python merge_old_new.py --old <00genshin.xlsx> --new out/crawl/all_posts.csv --outdir out/merged
"""
import argparse
import json
import os
import re
from collections import Counter

import pandas as pd

from regions import match_regions

CUTOFF = "2024-03-12"


def parse_date(s):
    m = re.match(r"(\d{4})/(\d{1,2})/(\d{1,2})", str(s or ""))
    if not m:
        return None
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--outdir", default="out/merged")
    ap.add_argument("--cutoff", default=CUTOFF)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    old = pd.read_excel(args.old, usecols=["CID", "PID", "UID", "time", "Post"])
    old = pd.DataFrame({
        "source": "old",
        "thread_id": old["CID"].astype(str),
        "pid": old["PID"].astype(str),
        "uid": old["UID"],
        "date": old["time"].map(parse_date),
        "text": old["Post"],
    })
    old["text"] = old["text"].astype(str).map(lambda s: " ".join(s.split()))
    old["date"] = pd.to_datetime(old["date"], errors="coerce").dt.date.astype(str)
    old = old.dropna(subset=["date"])

    new = pd.read_csv(args.new, usecols=["thread_id", "pid", "uid", "date", "text"])
    new["source"] = "new"
    new["thread_id"] = new["thread_id"].astype(str)
    new["pid"] = new["pid"].astype(str)
    new = new[new["date"] > args.cutoff]
    new["text"] = new["text"].astype(str).map(lambda s: " ".join(s.split()))

    merged = pd.concat([old, new], ignore_index=True)
    # 旧语料内部去重（窗口重叠产生的重复帖）
    merged = merged.drop_duplicates(subset=["thread_id", "pid"], keep="first")

    print(f"[merge] old={len(old)} (unique {len(old.drop_duplicates(subset=['thread_id','pid']))}) "
          f"new={len(new)} merged={len(merged)}")
    print(f"[merge] date {merged['date'].min()} ~ {merged['date'].max()}")

    hits = merged["text"].map(match_regions)
    merged["is_liyue"] = hits.map(lambda t: t[0])
    merged["is_inazuma"] = hits.map(lambda t: t[1])
    liyue = merged[merged["is_liyue"]]
    inazuma = merged[merged["is_inazuma"]]

    merged.to_csv(os.path.join(args.outdir, "merged_all_posts.csv"), index=False, encoding="utf-8-sig")
    liyue.to_csv(os.path.join(args.outdir, "merged_liyue_posts.csv"), index=False, encoding="utf-8-sig")
    inazuma.to_csv(os.path.join(args.outdir, "merged_inazuma_posts.csv"), index=False, encoding="utf-8-sig")

    stats = {
        "cutoff": args.cutoff,
        "old_rows": int(len(old)),
        "old_rows_dedup": int(len(old.drop_duplicates(subset=["thread_id", "pid"]))),
        "new_rows": int(len(new)),
        "merged_rows": int(len(merged)),
        "merged_date_min": str(merged["date"].min()),
        "merged_date_max": str(merged["date"].max()),
        "merged_per_year": {str(k): int(v) for k, v in sorted(Counter(merged["date"].str[:4]).items())},
        "liyue_posts": int(len(liyue)),
        "inazuma_posts": int(len(inazuma)),
        "new_only_liyue": int(liyue[liyue["source"] == "new"].shape[0]),
        "new_only_inazuma": int(inazuma[inazuma["source"] == "new"].shape[0]),
    }
    with open(os.path.join(args.outdir, "merge_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
