# -*- coding: utf-8 -*-
"""
crawl_ids.py — 按 ID 列表批量抓取スレッド（用于补齐 KAKO 枚举出的历史スレッド）

用法:
  python crawl_ids.py --ids out/kako/genshin_threads.json --outdir out/crawl --workers 4
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crawl_5ch_parallel import fetch, parse_page  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--outdir", default="out/crawl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = json.load(open(args.ids, encoding="utf-8"))
    rawdir = os.path.join(args.outdir, "raw")
    os.makedirs(rawdir, exist_ok=True)
    done_path = os.path.join(args.outdir, "threads.csv")
    have = set()
    if os.path.exists(done_path):
        import csv
        have = {r["thread_id"] for r in csv.DictReader(open(done_path, encoding="utf-8-sig"))}

    todo = [r for r in rows if str(r["tid"]) not in have]
    print(f"[ids] total={len(rows)} have={len(have)} todo={len(todo)}", flush=True)

    def work(r):
        tid = int(r["tid"])
        html_txt = fetch(tid)
        if html_txt is None:
            return tid, None
        part, title, posts, _ = parse_page(html_txt)
        with open(os.path.join(rawdir, f"{tid}.jsonl"), "w", encoding="utf-8") as f:
            for p in posts:
                p["thread_id"] = tid
                p["part"] = part
                p["title"] = title or r.get("title", "")
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return tid, (part, title or r.get("title", ""), len(posts))

    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, r): r for r in todo}
        for fut in as_completed(futs):
            tid, res = fut.result()
            if res is None:
                print(f"[ids] FAIL {tid}", flush=True)
                continue
            part, title, n = res
            ok += 1
            with open(done_path, "a", encoding="utf-8-sig") as f:
                f.write(f"{part},{tid},\"{title}\"\n")
            if ok % 10 == 0:
                print(f"[ids] ok={ok}/{len(todo)} latest part={part} posts={n}", flush=True)
    print(f"[ids] DONE ok={ok} failed={len(todo)-ok}", flush=True)


if __name__ == "__main__":
    main()
