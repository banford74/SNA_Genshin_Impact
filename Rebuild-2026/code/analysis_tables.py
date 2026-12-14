"""analysis_tables.py — 生成新论文 Section 5 所需表格（基于 lexicon_rebuild 的逐帖输出）"""
import ast
import json
import os

import numpy as np
import pandas as pd
from scipy import stats as st

CODE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
OUT = os.path.join(CODE, "out", "analysis")
EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]
DIMS = ["Valence", "Arousal", "Dominance"]


def load(region):
    r = pd.read_csv(os.path.join(OUT, f"lexicon_{region}.csv"), encoding="utf-8-sig")
    d = pd.read_csv(os.path.join(CODE, "out", "labels", f"{'ly' if region=='liyue' else 'iz'}_exclusive.csv"),
                    encoding="utf-8-sig")
    assert len(r) == len(d), (len(r), len(d))
    r["date"] = d["date"].values
    r["year"] = pd.to_datetime(r["date"], errors="coerce").dt.year
    return r


def main():
    ly, iz = load("liyue"), load("inazuma")
    rows, tests = [], {}
    for e in EMOTIONS:
        a = ly["hit_" + e] / ly["tokens"] * 100
        b = iz["hit_" + e] / iz["tokens"] * 100
        t, p = st.ttest_ind(a, b, equal_var=False)
        d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        ci = 1.96 * se
        tests["EWD_" + e] = {"ly_mean": round(a.mean(), 2), "ly_sd": round(a.std(ddof=1), 2),
                             "iz_mean": round(b.mean(), 2), "iz_sd": round(b.std(ddof=1), 2),
                             "diff": round(a.mean() - b.mean(), 2),
                             "ci95": [round(a.mean() - b.mean() - ci, 2), round(a.mean() - b.mean() + ci, 2)],
                             "t": round(float(t), 2), "p": float(p), "d": round(float(d), 2)}
        rows.append(tests["EWD_" + e])

    vads = {}
    for dim in DIMS:
        a = ly["vadscore_" + dim].astype(float)
        b = iz["vadscore_" + dim].astype(float)
        vads[dim] = {"ly": round(float(np.nanmean(a)), 3), "iz": round(float(np.nanmean(b)), 3)}

    pol = {}
    for name, df in (("liyue", ly), ("inazuma", iz)):
        pos = (df["pos"] > df["neg"]).mean() * 100
        neg = (df["neg"] > df["pos"]).mean() * 100
        pol[name] = {"pos": round(pos, 1), "neg": round(neg, 1), "neu": round(100 - pos - neg, 1),
                     "n": len(df), "tokens": int(df["tokens"].sum())}

    yearly = {}
    for name, df in (("liyue", ly), ("inazuma", iz)):
        g = df.groupby("year").agg(
            n=("tokens", "size"),
            fear=("hit_fear", "mean"),
            anger=("hit_anger", "mean"),
            joy=("hit_joy", "mean"),
            trust=("hit_trust", "mean"),
            pos=("pos", "mean"),
            tokens=("tokens", "mean"),
        )
        g = g[g.index.notna()].astype(float).round(2)
        yearly[name] = g.reset_index().to_dict("records")

    res = {"tests": tests, "vad": vads, "polarity": pol, "yearly": yearly}
    with open(os.path.join(OUT, "tables_sec5.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    md = []
    md.append("| Emotion | Liyue M (SD) | Inazuma M (SD) | Diff | 95% CI | t | p | d |")
    md.append("|---|---|---|---|---|---|---|---|")
    for e in EMOTIONS:
        x = tests["EWD_" + e]
        md.append(f"| {e} | {x['ly_mean']} ({x['ly_sd']}) | {x['iz_mean']} ({x['iz_sd']}) | {x['diff']:+.2f} "
                  f"| [{x['ci95'][0]}, {x['ci95'][1]}] | {x['t']} | {x['p']:.4f} | {x['d']:.2f} |")
    md.append("")
    md.append("VAD means: " + json.dumps(vads))
    md.append("Polarity: " + json.dumps(pol))
    md.append("")
    md.append("### By year (tokens-level means)")
    for name in ("liyue", "inazuma"):
        md.append(f"#### {name}")
        md.append("| year | n | mean_tokens | fear | anger | joy | trust | pos_rate |")
        md.append("|---|---|---|---|---|---|---|---|")
        for r in yearly[name]:
            md.append(f"| {int(r['year'])} | {int(r['n'])} | {r['tokens']:.1f} | {r['fear']:.2f} | {r['anger']:.2f} "
                      f"| {r['joy']:.2f} | {r['trust']:.2f} | {r['pos']:.3f} |")
    open(os.path.join(OUT, "tables_sec5.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
