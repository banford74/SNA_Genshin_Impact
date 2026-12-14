# -*- coding: utf-8 -*-
"""
crawl_5ch_parallel.py — 5ch 原神スレッド归档爬虫（fate.5ch.io），并行版

从最新スレッド part370 出发，沿 OP 里的「前スレ」链式回溯 part1→part370，
4 线程并发抓取每个线程的「全レス」页（Shift_JIS），解析为结构化 jsonl。

用法:
  python crawl_5ch_parallel.py --start 1796614829 --outdir out/crawl --workers 4
"""
import argparse
import html as htmllib
import json
import os
import re
import sys
import threading
import time
import urllib.request

from concurrent.futures import ThreadPoolExecutor, as_completed
from lxml import html as lhtml

BASE = "https://fate.5ch.io/test/read.cgi/gamef/{tid}/"
BOARD_RE = re.compile(r"/test/read\.cgi/gamef/(\d+)")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
LOCK = threading.Lock()


def fetch(tid, retries=3):
    url = BASE.format(tid=tid)
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            raw = urllib.request.urlopen(req, timeout=90).read()
            return raw.decode("cp932", "replace")
        except Exception as e:
            print(f"[warn] fetch {tid} attempt {k+1}: {e}", flush=True)
            time.sleep(2 + 2 * k)
    return None


def _content_text(div):
    parts = [div.text or ""]
    for el in div.iterchildren():
        parts.append("\n" if el.tag == "br" else "".join(el.itertext()))
        parts.append(el.tail or "")
    return htmllib.unescape("".join(parts)).strip()


def parse_page(html_txt):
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


def crawl(start, outdir, workers=4):
    rawdir = os.path.join(outdir, "raw")
    os.makedirs(rawdir, exist_ok=True)
    index = {}
    seen = set()
    log_path = os.path.join(outdir, "crawl_log.txt")

    def log(msg):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def work(tid):
        html_txt = fetch(tid)
        if html_txt is None:
            return tid, None
        part, title, posts, op_html = parse_page(html_txt)
        out_jsonl = os.path.join(rawdir, f"{tid}.jsonl")
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for p in posts:
                p["thread_id"] = tid
                p["part"] = part
                p["title"] = title
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return tid, (part, title, len(posts), prev_thread_links(op_html, tid))

    def submit(ex, pending, tid):
        # all callers hold LOCK
        if tid in seen:
            return
        seen.add(tid)
        pending.append(ex.submit(work, tid))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending = []
        submit(ex, pending, start)
        while pending:
            fut = pending.pop(0)
            try:
                tid, res = fut.result()
            except Exception as e:
                log(f"[error] {e}")
                continue
            if res is None:
                log(f"[error] fetch failed tid={tid}")
                continue
            part, title, n, prevs = res
            with LOCK:
                index[tid] = part
                for p in reversed(prevs):
                    submit(ex, pending, p)
                log(f"[ok] part={part} tid={tid} posts={n} prevs={prevs} "
                    f"discovered={len(seen)} done={len(index)}")
                with open(os.path.join(outdir, "threads.csv"), "w", encoding="utf-8-sig") as f:
                    f.write("part,thread_id,title\n")
                    for t, pa in sorted(index.items(), key=lambda kv: (kv[1] is None, kv[1] or 0)):
                        f.write(f"{pa},{t},\n")
    print(f"[done] threads={len(index)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1796614829)
    ap.add_argument("--outdir", default="out/crawl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    crawl(args.start, args.outdir, args.workers)


if __name__ == "__main__":
    main()
