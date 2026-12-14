# -*- coding: utf-8 -*-
"""
crawl_5ch.py — 5ch 原神スレッド归档爬虫（fate.5ch.io 镜像）

策略:
  1) 从给定的最新スレッド出发，解析 OP（最初レス）中的「前スレ」链接，逐级向前链式枚举
     同一板（gamef）上的全部原神スレッド（part1 → part370）。
  2) 每个线程用「全レス表示」URL 一次取回全部レス，解析为结构化记录：
     part, thread_id, pid, uid, name, date, text
  3) 每条线程写出 raw/<thread_id>.jsonl；threads.csv 记录 part/thread_id；支持断点续爬
     （已存在的 jsonl 跳过）。

用法:
  python crawl_5ch.py --start 1796614829 --outdir out/crawl --delay 0.8 [--max-threads 500]
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
import html as htmllib

try:
    from lxml import html as lhtml
except ImportError:  # pragma: no cover
    lhtml = None

BASE = "https://fate.5ch.io/test/read.cgi/gamef/{tid}/"
BOARD_RE = re.compile(r"/test/read\.cgi/gamef/(\d+)")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def fetch(tid, retries=3):
    url = BASE.format(tid=tid)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            raw = urllib.request.urlopen(req, timeout=90).read()
            return raw.decode("cp932", "replace")
        except Exception as e:
            print(f"[warn] fetch {tid} attempt {k+1}: {e}", file=sys.stderr)
            time.sleep(2 + 2 * k)
    return None


def _content_text(div):
    """post-content div -> plain text preserving <br>."""
    parts = [div.text or ""]
    for el in div.iterchildren():
        parts.append("\n" if el.tag == "br" else "".join(el.itertext()))
        parts.append(el.tail or "")
    return htmllib.unescape("".join(parts)).strip()


def parse_page(html_txt):
    if lhtml is None:
        raise RuntimeError("lxml is required")
    doc = lhtml.fromstring(html_txt)
    title = None
    t = doc.xpath("//title/text()")
    if t:
        title = htmllib.unescape(t[0]).strip()
    part = None
    if title:
        m = re.search(r"part\s*(\d+)", title, re.I)
        if m:
            part = int(m.group(1))
    posts = []
    for div in doc.xpath('//div[contains(@class,"clear") and contains(@class,"post")]'):
        pid = div.get("id") or div.get("data-id")
        if not pid or not str(pid).isdigit():
            continue
        pid = int(pid)
        date = ""
        dd = div.xpath('.//time[@class="date"]/text()')
        if dd:
            date = dd[0].strip()
        uid = div.get("data-userid", "")
        ub = div.xpath('.//button[contains(@class,"uid")]/text()')
        if ub:
            uid = re.sub(r"\s*\[\d+\]\s*$", "", ub[0].strip())
        name = ""
        nb = div.xpath('.//span[contains(@class,"postusername")]//b/a/text() | .//span[contains(@class,"postusername")]//b/text()')
        if nb:
            name = nb[0].strip()
        else:
            meta = div.xpath('.//span[contains(@class,"postusername")]/meta/@content')
            if meta:
                name = meta[0].split("(")[0].strip()
        cd = div.xpath('.//div[contains(@class,"post-content")]')
        text = _content_text(cd[0]) if cd else ""
        posts.append({"pid": pid, "date": date, "uid": uid, "name": name, "text": text})
    op_html = ""
    first = doc.xpath('//div[@id="1"]')
    if first:
        cd = first[0].xpath('.//div[contains(@class,"post-content")]')
        if cd:
            op_html = lhtml.tostring(cd[0], encoding="unicode")
    return part, title, posts, op_html


def prev_thread_links(op_html, cur):
    out = []
    for tid in BOARD_RE.findall(op_html):
        tid = int(tid)
        if tid != cur and tid not in out:
            out.append(tid)
    return out


def crawl(start, outdir, delay, max_threads=500):
    rawdir = os.path.join(outdir, "raw")
    os.makedirs(rawdir, exist_ok=True)
    index = {}
    queue = [start]
    seen = set()
    while queue and len(index) < max_threads:
        tid = queue.pop(0)
        if tid in seen:
            continue
        seen.add(tid)
        out_jsonl = os.path.join(rawdir, f"{tid}.jsonl")
        if os.path.exists(out_jsonl):
            # resume: skip fetch, but still need prev links -> refetch only if queue empty later
            print(f"[skip] {tid} already crawled")
            continue
        html_txt = fetch(tid)
        if html_txt is None:
            print(f"[error] skip {tid}", file=sys.stderr)
            continue
        part, title, posts, op_html = parse_page(html_txt)
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for p in posts:
                p["thread_id"] = tid
                p["part"] = part
                p["title"] = title
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        index[tid] = part
        prevs = prev_thread_links(op_html, tid)
        for p in reversed(prevs):
            if p not in seen and p not in queue:
                queue.append(p)
        print(f"[ok] part={part} tid={tid} posts={len(posts)} prevs={prevs} queue={len(queue)} total={len(index)}")
        time.sleep(delay)
    with open(os.path.join(outdir, "threads.csv"), "w", encoding="utf-8-sig") as f:
        f.write("part,thread_id,title\n")
        for tid, part in sorted(index.items(), key=lambda kv: (kv[1] is None, kv[1] or 0)):
            f.write(f"{part},{tid},\n")
    print(f"[done] threads={len(index)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1796614829)
    ap.add_argument("--outdir", default="out/crawl")
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--max-threads", type=int, default=500)
    args = ap.parse_args()
    crawl(args.start, args.outdir, args.delay, args.max_threads)


if __name__ == "__main__":
    main()
