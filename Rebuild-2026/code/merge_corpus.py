# -*- coding: utf-8 -*-
"""
merge_corpus.py 鈥?鍏ㄩ噺璇枡鍚堝苟锛氭柊琛ョ埇锛坧arts 1..370, 鏉冨▉锛?+ 鏃ц鏂欑己鍙ｏ紙鏃ф枃浠剁嫭鏈夌殑 part锛?
璁捐锛?026-12-14锛?
- 鏂扮埇鍙栬鐩?parts 1..228锛圞AKO 琛ラ綈锛? 249..370锛堥摼寮忕埇鍙栵級锛屾瘡涓嚎绋嬪畬鏁?0..1000 妤硷紱
- 鏃ц鏂?00genshin.xlsx 瑕嗙洊 parts 1..250锛堝惈 229..248 杩欎簺 KAKO 鏈敹褰曠殑 part锛夛紝
  鏃ц鏂欏唴閮ㄦ湁绐楀彛閲嶅彔閲嶅甯栵紙CID,PID,time 閲嶅锛夛紝浠ユ柊鐖彇涓哄噯鍘婚噸锛?- 鏈€缁堣鏂?= 鏂扮埇鍙栧叏閮?+ 鏃ц鏂欎腑"鏂扮埇鍙栨病鏈夌殑 part"鐨勮锛屾寜 (part,pid) 鍘婚噸锛堟柊浼樺厛锛夈€?
鐢ㄦ硶:
  python merge_corpus.py --old 00genshin.xlsx --new out/crawl/all_posts.csv --outdir out/merged
"""
import argparse
import json
import os
import re
from collections import Counter

import pandas as pd

from regions import match_regions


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
    ap.add_argument("--cutoff", default="2024-03-12", help="璁烘枃璇枡鎴鏃ワ紝鐢ㄤ簬鍙瘮缁熻")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---- new (authoritative) ----
    new = pd.read_csv(args.new, usecols=["thread_id", "part", "pid", "uid", "date", "text"])
    new["source"] = "new"
    new["thread_id"] = new["thread_id"].astype(str)
    new["pid"] = new["pid"].astype(str)
    new["part"] = pd.to_numeric(new["part"], errors="coerce").astype(float)
    new = new.dropna(subset=["part"])
    new["part"] = new["part"].astype(int)
    new_parts = set(new["part"])
    print(f"[merge] new: {len(new)} posts, parts {min(new_parts)}..{max(new_parts)}, "
          f"threads {new['thread_id'].nunique()}")

    # ---- old (fill gaps only) ----
    old = pd.read_excel(args.old, usecols=["CID", "PID", "UID", "time", "Post"])
    old = pd.DataFrame({
        "source": "old",
        "part": pd.to_numeric(old["CID"], errors="coerce"),
        "pid": old["PID"].astype(str),
        "uid": old["UID"].astype(str),
        "date": old["time"].map(parse_date),
        "text": old["Post"].map(lambda s: " ".join(str(s).split())),
    })
    old = old.dropna(subset=["part", "date"])
    old["part"] = old["part"].astype(int)
    old_gap = old[~old["part"].isin(new_parts)].copy()
    old_gap_parts = sorted(set(old_gap["part"]))
    print(f"[merge] old: {len(old)} rows, parts {min(old['part'])}..{max(old['part'])}; "
          f"gap parts ({len(old_gap_parts)}): {old_gap_parts} -> rows {len(old_gap)}")

    merged = pd.concat([new[["source", "part", "pid", "uid", "date", "text"]],
                        old_gap[["source", "part", "pid", "uid", "date", "text"]]],
                       ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=["part", "pid"], keep="first")
    print(f"[merge] concat {before} -> dedup {len(merged)}")

    hits = merged["text"].map(match_regions)
    merged["is_liyue"] = hits.map(lambda t: t[0])
    merged["is_inazuma"] = hits.map(lambda t: t[1])
    merged["liyue_terms"] = hits.map(lambda t: "|".join(t[2]))
    merged["inazuma_terms"] = hits.map(lambda t: "|".join(t[3]))

    merged.sort_values(["part", "pid"], inplace=True)
    merged.reset_index(drop=True).to_csv(
        os.path.join(args.outdir, "merged_all_posts.csv"), index=False, encoding="utf-8-sig")

    def subset(df):
        return {
            "n": int(len(df)),
            "liyue": int(df["is_liyue"].sum()),
            "inazuma": int(df["is_inazuma"].sum()),
            "both": int((df["is_liyue"] & df["is_inazuma"]).sum()),
            "threads": int(df["part"].nunique()),
            "date_min": str(df["date"].min()),
            "date_max": str(df["date"].max()),
            "per_year": {str(k): int(v) for k, v in sorted(Counter(df["date"].str[:4]).items())},
        }

    old_visible = merged[merged["date"] <= args.cutoff]
    stats = {
        "new_posts": int(len(new)),
        "old_rows": int(len(old)),
        "old_gap_parts": [int(p) for p in old_gap_parts],
        "old_gap_rows": int(len(old_gap)),
        "merged_all": subset(merged),
        "merged_cutoff_2024_03_12": subset(old_visible),
        "old_file_region_counts": {"liyue": 35571, "inazuma": 32854},
        "top_liyue_terms": Counter(t for ts in merged.loc[merged["is_liyue"], "liyue_terms"]
                                   for t in ts.split("|") if t).most_common(15),
        "top_inazuma_terms": Counter(t for ts in merged.loc[merged["is_inazuma"], "inazuma_terms"]
                                     for t in ts.split("|") if t).most_common(15),
    }
    with open(os.path.join(args.outdir, "merge_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

