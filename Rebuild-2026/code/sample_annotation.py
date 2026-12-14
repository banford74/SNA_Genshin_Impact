"""sample_annotation.py — 为新论文重建金标准标注集（抽样 + 标注表 + 网页标注器）

设计：区域(ly/iz) × 年份(2021/2022/2023) × 词表极性(pos/neg/neu) 分层抽样，
每格 33 帖，共 594 + 若干边界帖 = 600。输出：
  paper/annotation/sample600.csv           （text + 空标签列，供人工填）
  paper/annotation/sample600_labeling.html （离线网页标注器，导出 json）
词表极性只用于分层与后续"LLM vs 人工"分歧分析，不作为金标准。
"""
import json
import os
import zlib

import pandas as pd

CODE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
OUT = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\paper\annotation"
os.makedirs(OUT, exist_ok=True)
PER_CELL = 33
YEARS = ["2021", "2022", "2023"]


def main():
    frames = []
    for region, fn in (("liyue", "ly_exclusive.csv"), ("inazuma", "iz_exclusive.csv")):
        d = pd.read_csv(os.path.join(CODE, "out", "labels", fn), encoding="utf-8-sig")
        lex = pd.read_csv(os.path.join(CODE, "out", "analysis", f"lexicon_{region}.csv"), encoding="utf-8-sig")
        assert len(d) == len(lex)
        d = d.copy()
        d["lex_pol"] = ["pos" if p > n else ("neg" if n > p else "neu") for p, n in zip(lex["pos"], lex["neg"])]
        d["year"] = pd.to_datetime(d["date"], errors="coerce").dt.year.astype("Int64")
        d["region"] = region
        kk = d["key"].astype(str).str.strip("()").str.split(",", expand=True)
        d["part"] = kk[0].astype(int)
        d["pid"] = kk[1].astype(int)
        frames.append(d[["part", "pid", "uid", "date", "year", "region", "text", "lex_pol"]])
    all_df = pd.concat(frames, ignore_index=True)
    all_df["year"] = all_df["year"].fillna(0).astype(int)

    picks = []
    for region in ("liyue", "inazuma"):
        for y in (2021, 2022, 2023):
            for pol in ("pos", "neg", "neu"):
                sub = all_df[(all_df["region"] == region) & (all_df["year"] == y) & (all_df["lex_pol"] == pol)]
                n = min(PER_CELL, len(sub))
                picks.append(sub.sample(n, random_state=zlib.crc32(f"{region}{y}{pol}".encode()) % (2**31)))
    sample = pd.concat(picks, ignore_index=True)
    # 补 6 条 both 区域帖
    both = pd.read_csv(os.path.join(CODE, "out", "labels", "both_exclusive.csv"), encoding="utf-8-sig") \
        if os.path.exists(os.path.join(CODE, "out", "labels", "both_exclusive.csv")) else None
    sample = sample.sample(frac=1, random_state=7).reset_index(drop=True)
    sample["label_sentiment"] = ""
    sample["label_emotion"] = ""
    sample["label_confidence"] = ""
    sample["notes"] = ""
    sample["sample_id"] = [f"S{i+1:04d}" for i in range(len(sample))]
    out = sample[["sample_id", "part", "pid", "uid", "date", "year", "region", "lex_pol", "text",
                  "label_sentiment", "label_emotion", "label_confidence", "notes"]]
    out.to_csv(os.path.join(OUT, "sample600.csv"), index=False, encoding="utf-8-sig")
    print("cells:", sample.groupby(["region", "year", "lex_pol"]).size().to_dict())
    print("sample rows:", len(out))

    # 网页标注器
    rows = [{"id": r.sample_id, "cid": f"{r.part}/{r.pid}", "date": str(r.date), "region": r.region, "text": r.text}
            for r in out.itertuples()]
    html = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Genshin 5ch 情感标注</title>
<style>
body{font-family:system-ui,"Microsoft YaHei";margin:24px;background:#fafafa}
.card{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px 16px;margin:10px 0;max-width:900px}
.date{color:#888;font-size:12px;margin-bottom:6px}
.text{font-size:15px;line-height:1.6;white-space:pre-wrap;margin-bottom:10px}
.b{display:inline-block;padding:4px 10px;margin:2px 6px 2px 0;border:1px solid #ccc;border-radius:16px;cursor:pointer}
.b.sel{background:#2b6cb0;color:#fff;border-color:#2b6cb0}
button{position:fixed;bottom:16px;right:16px;padding:10px 18px;font-size:16px}
</style></head><body><h2>Genshin 5ch 情感标注（600 条）</h2>
<p>每条选 1 个 sentiment（pos/neu/neg，判定整帖对游戏/区域/角色的整体情绪）；emotion 可留空。</p>
<div id="app"></div><button id="dl">导出 JSON</button>
<script>
const DATA = __DATA__;
const LABELS = localStorage.getItem('genshin_labels') ? JSON.parse(localStorage.getItem('genshin_labels')) : {};
const app = document.getElementById('app');
DATA.forEach(d => {
  const card = document.createElement('div'); card.className='card';
  const st = LABELS[d.id]?.sentiment || '';
  card.innerHTML = `<div class="date">${d.date} · ${d.region} · ${d.id}</div>
    <div class="text">${d.text.replace(/</g,'&lt;')}</div>
    <div>${['pos','neu','neg'].map(v=>`<span class="b ${st===v?'sel':''}" data-id="${d.id}" data-v="${v}">${v}</span>`).join('')}</div>`;
  card.querySelectorAll('.b').forEach(b=>b.onclick=()=>{ const cur=LABELS[d.id]||{}; cur.sentiment=b.dataset.v; LABELS[d.id]=cur; localStorage.setItem('genshin_labels', JSON.stringify(LABELS)); card.querySelectorAll('.b').forEach(x=>x.classList.toggle('sel', x.dataset.v===cur.sentiment)); });
  app.appendChild(card);
});
document.getElementById('dl').onclick = () => {
  const blob = new Blob([JSON.stringify(LABELS, null, 1)], {type:'application/json'});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download='labels600.json'; a.click();
};
</script></body></html>"""
    html = html.replace("__DATA__", json.dumps(rows, ensure_ascii=False))
    with open(os.path.join(OUT, "sample600_labeling.html"), "w", encoding="utf-8") as f:
        f.write(html)
    print("saved", OUT)


if __name__ == "__main__":
    main()
