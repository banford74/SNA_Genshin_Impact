# -*- coding: utf-8 -*-
"""
aggregate_regions.py — 把爬下来的全量帖子聚合为 璃月/稻妻 两个子集

输入: out/crawl/raw/*.jsonl （每线程一个文件）
输出: out/crawl/all_posts.csv, liyue_posts.csv, inazuma_posts.csv, stats.json
"""
import glob
import json
import os
import re
import statistics
from collections import Counter

import pandas as pd

from regions import match_regions

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("AGG_DIR") or os.path.join(CODE_DIR, "out", "crawl")


def parse_date(s):
    m = re.match(r"(\d{4})/(\d{1,2})/(\d{1,2})", s or "")
    if not m:
        return None
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def load_all():
    rows = []
    for fp in sorted(glob.glob(os.path.join(OUT_DIR, "raw", "*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                p = json.loads(line)
                p["date"] = parse_date(p.get("date"))
                if p["date"] is None:
                    continue
                p["text"] = " ".join((p.get("text") or "").split())
                rows.append(p)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["thread_id", "pid"])
    return df


def main():
    df = load_all()
    print(f"[aggregate] posts total: {len(df)}  threads: {df['thread_id'].nunique()} "
          f" parts: {df['part'].min()}..{df['part'].max()}")
    print(f"[aggregate] date range: {df['date'].min()} ~ {df['date'].max()}")

    hits = df["text"].map(match_regions)
    df["is_liyue"] = hits.map(lambda t: t[0])
    df["is_inazuma"] = hits.map(lambda t: t[1])
    df["liyue_terms"] = hits.map(lambda t: "|".join(t[2]))
    df["inazuma_terms"] = hits.map(lambda t: "|".join(t[3]))

    liyue = df[df["is_liyue"]].reset_index(drop=True)
    inazuma = df[df["is_inazuma"]].reset_index(drop=True)
    both = df[df["is_liyue"] & df["is_inazuma"]]

    out_all = os.path.join(OUT_DIR, "all_posts.csv")
    df.to_csv(out_all, index=False, encoding="utf-8-sig")
    liyue.to_csv(os.path.join(OUT_DIR, "liyue_posts.csv"), index=False, encoding="utf-8-sig")
    inazuma.to_csv(os.path.join(OUT_DIR, "inazuma_posts.csv"), index=False, encoding="utf-8-sig")

    stats = {
        "posts_total": int(len(df)),
        "threads": int(df["thread_id"].nunique()),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "liyue_posts": int(len(liyue)),
        "inazuma_posts": int(len(inazuma)),
        "both_regions_posts": int(len(both)),
        "posts_per_year": {str(k): int(v) for k, v in sorted(Counter(df["date"].str[:4]).items())},
        "liyue_per_year": {str(k): int(v) for k, v in sorted(Counter(liyue["date"].str[:4]).items())},
        "inazuma_per_year": {str(k): int(v) for k, v in sorted(Counter(inazuma["date"].str[:4]).items())},
        "top_liyue_terms": Counter(t for ts in liyue["liyue_terms"] for t in ts.split("|") if t).most_common(15),
        "top_inazuma_terms": Counter(t for ts in inazuma["inazuma_terms"] for t in ts.split("|") if t).most_common(15),
        "avg_len_liyue": round(statistics.mean(liyue["text"].str.len()), 1) if len(liyue) else 0,
        "avg_len_inazuma": round(statistics.mean(inazuma["text"].str.len()), 1) if len(inazuma) else 0,
    }
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
