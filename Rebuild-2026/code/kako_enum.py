# -*- coding: utf-8 -*-
"""
kako_enum.py — 利用 KAKOLOG 按日归档页枚举「原神」全部历史スレッド

KAKOLOG: https://fate.5ch.io/gamef/kako/kako0000.html
每个日期有 kakoday-YYYYMMDD.html，列出该日 active 的スレッド（标题+链接）。
用法: python kako_enum.py
输出: out/kako/genshin_threads.json  (list of {tid, title})
"""
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://fate.5ch.io/gamef/kako/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(CODE_DIR, "out", "kako")

LINK_RE = re.compile(r'href="(/test/read\.cgi/gamef/(\d+)/[^"]*)"[^>]*>(.*?)</a>', re.S)
TAG_RE = re.compile(r"<[^>]+>")


def fetch(url, retries=3):
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
        except Exception as e:
            if k == retries - 1:
                return None
            time.sleep(1.5 + 1.5 * k)


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = fetch(BASE + "kako0000.html")
    if not idx:
        raise SystemExit("kako index fetch failed")
    days = sorted(set(re.findall(r'href="\./(kakoday-\d{8}\.html)"', idx)))
    print(f"[kako] daily pages: {len(days)}", flush=True)

    found = {}

    def scan(day):
        txt = fetch(BASE + day)
        if not txt:
            return day, 0
        n = 0
        for href, tid, raw_title in LINK_RE.findall(txt):
            title = TAG_RE.sub("", raw_title).strip()
            if "原神" in title and "gamef" in href:
                t = tid
                if t not in found:
                    found[t] = title
                    n += 1
        return day, n

    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, (day, n) in enumerate(ex.map(scan, days), 1):
            if i % 50 == 0 or n:
                print(f"[kako] {i}/{len(days)} {day} new={n} total={len(found)}", flush=True)

    rows = [{"tid": int(k), "title": v} for k, v in found.items()]
    rows.sort(key=lambda r: r["tid"], reverse=True)
    with open(os.path.join(OUT, "genshin_threads.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"[kako] DONE threads={len(rows)}")


if __name__ == "__main__":
    main()
