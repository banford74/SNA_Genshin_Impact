"""prelabel_cloud.py — 用任意 OpenAI 兼容 API 做 594 条预标（模板）

环境变量：
  LLM_BASE   https://opencode.ai/inference/go/openai/v1   （或 deepseek/月之暗面等兼容端点）
  LLM_KEY    sk-...（不要写进代码/仓库）
  LLM_MODEL  deepseek-v4.1-flash

用法：python prelabel_cloud.py --limit 5 --workers 4
输出：paper/annotation/prelabels_out/cloud.jsonl（可续跑，已完成的 cid 跳过）
合并：python merge_prelabels.py
"""
import argparse
import concurrent.futures as cf
import io
import json
import os
import re
import time
import urllib.request

BASE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace"
ANN = BASE + r"\paper\annotation"
DATA = ANN + r"\online\data.json"
OUT = ANN + r"\prelabels_out\cloud.jsonl"

SYS = ("你是日语 5ch 帖子情感标注员。判断投稿者对《原神》区域/角色/剧情的整体态度；"
       "注意动漫游戏圈黑话、反讽、夸张用法；只输出 JSON。")
PROMPT = """帖子（日语）：
{text}

输出 JSON（仅这些键）：
{{"sentiment":"positive|neutral|negative","emotions":[从 anger,anticipation,disgust,fear,joy,sadness,surprise,trust 选0-3个],"confidence":1,"note":"≤40字"}}
sentiment 指整体态度；反讽/黑话/多义写进 note。"""


def parse(s):
    if not s:
        return None
    s = re.sub(r"```json|```", "", s).strip()
    i = s.find("{")
    if i < 0:
        return None
    try:
        return json.loads(s[i:s.rfind("}") + 1])
    except Exception:
        return None


def call(base, key, model, text):
    body = json.dumps({
        "model": model, "temperature": 0.2, "max_tokens": 200,
        "messages": [{"role": "system", "content": SYS},
                     {"role": "user", "content": PROMPT.format(text=text[:900])}],
    }).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=90) as r:
        j = json.loads(r.read().decode())
    return j["choices"][0]["message"]["content"]


def done_cids():
    s = set()
    if os.path.exists(OUT):
        for line in io.open(OUT, encoding="utf-8"):
            try:
                s.add(json.loads(line)["cid"])
            except Exception:
                pass
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    base = os.environ["LLM_BASE"]
    key = os.environ["LLM_KEY"]
    model = os.environ.get("LLM_MODEL", "deepseek-v4.1-flash")

    items = json.load(io.open(DATA, encoding="utf-8"))
    have = done_cids()
    todo = [it for it in items if it["cid"] not in have]
    if args.limit:
        todo = todo[: args.limit]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = io.open(OUT, "a", encoding="utf-8")
    lock = __import__("threading").Lock()
    t0 = time.time()
    n_ok = 0

    def work(it):
        nonlocal n_ok
        try:
            raw = call(base, key, model, it["text"])
            rec = parse(raw) or {"sentiment": "", "emotions": [], "confidence": 0, "note": ""}
        except Exception as e:  # noqa: BLE001
            rec = {"sentiment": "", "emotions": [], "confidence": 0, "note": "ERR " + str(e)[:80]}
        rec["cid"] = it["cid"]
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            n_ok += 1
            if n_ok % 20 == 0:
                el = time.time() - t0
                print(f"{n_ok}/{len(todo)} {el/max(n_ok,1):.1f}s/条 ETA {el/n_ok*(len(todo)-n_ok)/60:.0f}min", flush=True)

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    print("done", n_ok, "->", OUT)


if __name__ == "__main__":
    main()
