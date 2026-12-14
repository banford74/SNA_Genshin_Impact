"""prelabel_qwen.py — 用本地 Qwen3-VL-4B 对 594 条标注样本预标（text-only）

输出：paper/annotation/prelabels.json   {cid: {sentiment, emotions[], confidence, note}}
      （中途崩溃可从 prelabels.jsonl 续跑）

运行（必须用本地 VLM 环境）：
  D:\envs\vlm\Scripts\python.exe prelabel_qwen.py --limit 5   # 先试 5 条看速度/格式
  D:\envs\vlm\Scripts\python.exe prelabel_qwen.py            # 全量 594
"""
import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import (AutoModelForImageTextToText, AutoProcessor,
                          BitsAndBytesConfig)

MODEL_DIR = r"D:\ua_data\models\Qwen3-VL-4B-Instruct"
BASE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace"
DATA = BASE + r"\paper\annotation\online\data.json"
OUT = BASE + r"\paper\annotation\prelabels.json"
JSONL = BASE + r"\paper\annotation\prelabels.jsonl"

SYS = ("あなたは日本語SNS（5ch）の投稿を分析する熟練アノテーターです。"
       "ゲーム『原神』の地域（璃月/稲妻）・キャラクター・ストーリーに関する投稿を読み、"
       "投稿者が示している態度を判定します。"
       "アニメ・ゲーム文化の言い回し（黒話、反語、皮肉、強調の俗語、キャラ名の愛称）に注意してください。"
       "出力はJSONのみ。前置き・説明・マークダウンは禁止。")

USER = """投稿本文（日本語、5ch）:
<POST>
{text}
</POST>

判定タスク:
1. sentiment: 投稿全体がゲーム/地域/キャラクターに対して示す態度。
   - "positive": 好意的・称賛・愛着・期待（皮肉でない限り）
   - "negative": 不満・批判・嫌悪・失望
   - "neutral": 事実報告・質問・情報共有・どちらでもない
2. emotions: NRC 8感情のうち、本文中に語彙として明確に表れているものだけ（0〜3個）。
   候補: anger, anticipation, disgust, fear, joy, sadness, surprise, trust
   皮肉・反語で感情語が逆用されている場合は、その語を入れず note に書く。
3. confidence: 1=低い 2=中 3=高い（文脈不足・多義で迷う場合は1）
4. note: 判定理由を1文（黒話/反語/多義の場合は必ず書く）。日本語で40字以内。

出力JSON形式（このキーだけ）:
{{"sentiment":"positive|neutral|negative","emotions":["..."],"confidence":3,"note":"..."}}"""


def build_messages(text):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYS}]},
        {"role": "user", "content": [{"type": "text", "text": USER.format(text=text[:900])}]},
    ]


def parse_json_loose(s):
    if not s:
        return None
    s = re.sub(r"```json|```", "", s).strip()
    i = s.find("{")
    if i < 0:
        return None
    body = s[i:]
    for cand in (body, body[: body.rfind("}") + 1] if body.rfind("}") > 0 else None):
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            pass
    return None


def load_done():
    done = {}
    if os.path.exists(JSONL):
        for line in open(JSONL, encoding="utf-8"):
            try:
                r = json.loads(line)
                done[r["cid"]] = r
            except Exception:
                pass
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    items = json.load(open(DATA, encoding="utf-8"))
    done = load_done()
    todo = [it for it in items if it["cid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"total={len(items)} done={len(done)} todo={len(todo)}", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, quantization_config=bnb, device_map={"": 0},
        torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.eval()
    tok = processor.tokenizer

    t0 = time.time()
    jsonl = open(JSONL, "a", encoding="utf-8")
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        texts = [processor.apply_chat_template(build_messages(it["text"]), tokenize=False,
                                               add_generation_prompt=True) for it in batch]
        enc = processor(text=texts, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=96, do_sample=False)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        for it, row in zip(batch, new_tokens):
            raw = tok.decode(row, skip_special_tokens=True)
            rec = parse_json_loose(raw)
            if not rec:
                rec = {"sentiment": "", "emotions": [], "confidence": 0,
                       "note": "", "raw": raw[:200]}
            rec["cid"] = it["cid"]
            rec["model"] = "Qwen3-VL-4B-Instruct"
            jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jsonl.flush()
            done[it["cid"]] = rec
        n = start + len(batch)
        el = time.time() - t0
        eta = el / max(n, 1) * (len(todo) - n)
        print(f"{n}/{len(todo)}  {el/max(n,1):.1f}s/条  ETA {eta/60:.0f}min", flush=True)

    json.dump(done, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    bad = [c for c, r in done.items() if not r.get("sentiment")]
    print(f"saved {OUT}  n={len(done)}  unparsed={len(bad)}")
    if bad[:5]:
        print("unparsed examples:", bad[:5])


if __name__ == "__main__":
    main()
