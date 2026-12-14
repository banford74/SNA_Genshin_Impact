"""lexicon_rebuild.py
在新语料（旧标签唯一化版）上重跑词表情感分析，修正旧管线的两个缺陷：
  1) 旧代码按空格切词（日语无空格），这里用 Fugashi/UniDic 形态素解析；
  2) 旧代码直接拿 wordpiece 匹配词表，这里按 lemma + surface 双重匹配 NRC 词表。
指标（操作化定义，新论文 §3 用）：
  EWD%   每帖该情绪词命中数 / 词数 * 100，再取区域均值（表 3/4 的 Av. EMD）
  EWS%   显著情绪词（含该情绪词的帖中，密度高于区域均值的命中词）占该情绪命中词的比例
  AI%    每帖 VAD 词（valence/arousal/dominance）命中词占比 * 100，再取区域均值
  Lex    词表极性：pos>neg 为 positive、neg>pos 为 negative，否则 neutral
输出 out/analysis/lexicon_{region}.csv 与 lexicon_summary.json
"""
import json
import os
import re

import numpy as np
import pandas as pd
from fugashi import Tagger

WORK = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
BASE = r"C:\Users\12275\OneDrive\Desktop\亚文化情感分析"
EMO = os.path.join(BASE, "情感分析", "analysis", "Japanese-NRC-EmoLex.csv")
VAD = os.path.join(BASE, "情感分析", "analysis", "Japanese-NRC-VAD-Lexicon.csv")
OUT = os.path.join(WORK, "out", "analysis")

EMOTIONS = ["anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust"]


def load_lex(path, cols):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.dropna(subset=["word"])
    out = {}
    for c in cols:
        if c not in df.columns:
            print("missing col", c, "in", path)
            continue
        sub = df[["word", c]].dropna()
        sub = sub[sub[c] > 0]
        sub["word"] = sub["word"].astype(str).str.strip()
        out[c] = dict(zip(sub["word"], sub[c].astype(float)))
    return out


def load_polarity():
    # NRC EmoLex positive/negative 词表
    pos, neg = set(), set()
    df = pd.read_csv(EMO, encoding="utf-8-sig")
    for col, target in (("positive", pos), ("negative", neg)):
        if col in df.columns:
            sub = df[df[col] == 1]["word"].dropna().astype(str).str.strip()
            target.update(sub)
    return pos, neg


def main():
    os.makedirs(OUT, exist_ok=True)
    emo = load_lex(EMO, EMOTIONS + ["positive", "negative"])
    vad = load_lex(VAD, ["Valence", "Arousal", "Dominance"])
    pos_set, neg_set = load_polarity()
    tagger = Tagger()

    def tokens(text):
        out = []
        for tok in tagger(str(text)):
            s = str(tok.surface).strip()
            if not s or re.fullmatch(r"[\s\W_]+", s):
                continue
            lem = None
            try:
                lem = tok.feature.lemma
            except Exception:
                pass
            if lem and lem != "*":
                out.append(lem) if lem not in out else None
            out.append(s)
        return out

    def analyze(df, region):
        rows = []
        for text in df["text"]:
            toks = tokens(text)
            n = len(toks) if toks else 1
            rec = {"region": region, "tokens": n}
            for e in EMOTIONS:
                lex = emo.get(e, {})
                rec["hit_" + e] = sum(1 for t in toks if t in lex)
            rec["vad_"] = {}
            for dim in ["Valence", "Arousal", "Dominance"]:
                m = vad.get(dim, {})
                vals = [m[t] for t in toks if t in m]
                rec["vad_"][dim] = float(np.mean(vals)) if vals else np.nan
                rec["vadhit_" + dim] = len(vals)
                rec["vadscore_" + dim] = rec["vad_"][dim]
            p = sum(1 for t in toks if t in pos_set)
            q = sum(1 for t in toks if t in neg_set)
            rec["pos"] = p
            rec["neg"] = q
            rows.append(rec)
        return pd.DataFrame(rows)

    summary = {}
    frames = {}
    for region, fn in (("liyue", "ly_exclusive.csv"), ("inazuma", "iz_exclusive.csv")):
        df = pd.read_csv(os.path.join(WORK, "out", "labels", fn), encoding="utf-8-sig")
        print(region, "posts:", len(df))
        r = analyze(df, region)
        frames[region] = r
        r.drop(columns=["vad_"]).to_csv(os.path.join(OUT, f"lexicon_{region}.csv"), index=False, encoding="utf-8-sig")
        row = {"n": int(len(r)), "mean_tokens": float(r["tokens"].mean())}
        for e in EMOTIONS:
            dens = (r["hit_" + e] / r["tokens"] * 100).replace([np.inf, -np.inf], 0).fillna(0)
            mean_dens = float(dens.mean())
            seam = int(r["hit_" + e].sum())
            sew = int(r.loc[dens > mean_dens, "hit_" + e].sum())
            row["EWD_" + e] = round(mean_dens, 2)
            row["EWS_" + e] = round(sew / seam, 4) if seam else 0.0
            row["sew_" + e] = sew
        for dim in ["Valence", "Arousal", "Dominance"]:
            row["AI_" + dim] = round(float(r["vadscore_" + dim].mean()), 3)
            row["VADhit_" + dim] = int(r["vadhit_" + dim].sum())
        pos = int((r["pos"] > r["neg"]).sum())
        neg = int((r["neg"] > r["pos"]).sum())
        neu = int(len(r) - pos - neg)
        row.update({"lex_positive_pct": round(pos / len(r) * 100, 2),
                    "lex_negative_pct": round(neg / len(r) * 100, 2),
                    "lex_neutral_pct": round(neu / len(r) * 100, 2)})
        summary[region] = row
        print(json.dumps(row, ensure_ascii=False))
    with open(os.path.join(OUT, "lexicon_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Welch t 检验 + Cohen's d（Liyue vs Inazuma，按帖密度）
    from scipy import stats as st
    ly, iz = frames["liyue"], frames["inazuma"]
    tests = {}
    for e in EMOTIONS:
        a = (ly["hit_" + e] / ly["tokens"] * 100).values
        b = (iz["hit_" + e] / iz["tokens"] * 100).values
        t, p = st.ttest_ind(a, b, equal_var=False)
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        tests["EWD_" + e] = {"t": round(float(t), 3), "p": round(float(p), 6),
                             "d": round(float((a.mean() - b.mean()) / pooled), 3)}
    with open(os.path.join(OUT, "tests_regions.json"), "w", encoding="utf-8") as f:
        json.dump(tests, f, ensure_ascii=False, indent=2)
    print(json.dumps(tests, ensure_ascii=False, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
