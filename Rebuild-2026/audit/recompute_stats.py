# -*- coding: utf-8 -*-
"""
recompute_stats.py — 复核《Affective Interaction in Hybrid ACG Culture》论文中的
NLP 情感分析结果与宏观差异检验，对照 亚文化情感分析\统计分析\ 下的结果文件。

数据源（原始位置，勿改动）:
  C:\\Users\\12275\\OneDrive\\Desktop\\亚文化情感分析\\统计分析\\SA_results.xlsx
  C:\\Users\\12275\\OneDrive\\Desktop\\亚文化情感分析\\统计分析\\Liyue_SA_results.xlsx
  C:\\Users\\12275\\OneDrive\\Desktop\\亚文化情感分析\\统计分析\\Inazuma_SA_results.xlsx

运行:
  python recompute_stats.py            # 输出到 stdout
  python recompute_stats.py --save     # 追加写入同目录 audit_results.txt
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

BASE = r"C:\Users\12275\OneDrive\Desktop\亚文化情感分析\统计分析"

# 论文报告值（Table 1 / Table 5）
PAPER = {
    "inazuma_pos_rate_nlp": 0.2338,
    "liyue_pos_rate_nlp": 0.2161,
    "chi2": 9285.078,
    "cramers_v": 0.368,
    "n_liyue": 35572,
    "n_inazuma": 32285,
}

# GitHub 上 SA.py 的真实输出（untrained head 偏置）:
#   Positive=0 / Negative=1 / Neutral=2 的 argmax 映射为 0=Positive,1=Negative,else Neutral


def label_dist(path, name):
    df = pd.read_excel(path)
    n = len(df)
    vc = df["Sentiment"].value_counts()
    print(f"\n== {name} ==  rows={n}")
    for k in ["Positive", "Neutral", "Negative"]:
        c = int(vc.get(k, 0))
        print(f"  {k:8s} {c:7d}  ({c / n * 100:6.2f}%)")
    return df


def chi2_v(df):
    ct = pd.crosstab(df["region"], df["Sentiment"])
    obs = ct.values.astype(float)
    n = obs.sum()
    rs = obs.sum(1, keepdims=True)
    cs = obs.sum(0, keepdims=True)
    exp = rs @ cs / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = ((obs - exp) ** 2 / exp).sum()
    v = np.sqrt(chi2 / (n * (min(obs.shape) - 1)))
    print("\n== region x Sentiment ==")
    print(ct)
    print(f"chi2={chi2:.3f}   n={n:.0f}   CramersV={v:.3f}")
    print(f"paper: chi2={PAPER['chi2']}   CramersV={PAPER['cramers_v']}")
    return chi2, v


def table1_check(df_full):
    print("\n== 论文 Table 1 (NLP 正类率) 复核 ==")
    for region in df_full["region"].unique():
        sub = df_full[df_full["region"] == region]
        rate = (sub["Sentiment"] == "Positive").mean()
        key = "inazuma_pos_rate_nlp" if region == "Inazuma" else "liyue_pos_rate_nlp"
        print(f"  {region:8s} actual={rate:.4f}   paper={PAPER[key]:.4f}   "
              f"{'MATCH' if abs(rate - PAPER[key]) < 0.005 else '*** MISMATCH ***'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    buf = io.StringIO()
    ctx = io.StringIO()
    _stdout, sys.stdout = sys.stdout, ctx

    df_full = label_dist(os.path.join(BASE, "SA_results.xlsx"), "SA_results.xlsx (全量)")
    label_dist(os.path.join(BASE, "Liyue_SA_results.xlsx"), "Liyue_SA_results.xlsx")
    label_dist(os.path.join(BASE, "Inazuma_SA_results.xlsx"), "Inazuma_SA_results.xlsx")
    chi2_v(df_full)
    table1_check(df_full)

    sys.stdout = _stdout
    out = ctx.getvalue()
    print(out)
    if args.save:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "audit_results.txt"), "a", encoding="utf-8") as f:
            f.write(out)


if __name__ == "__main__":
    main()
