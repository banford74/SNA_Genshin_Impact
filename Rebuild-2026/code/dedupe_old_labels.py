"""dedupe_old_labels.py
按旧论文口径清理区域标签：
  * (CID, PID) 唯一化（旧文件内部有重复行）
  * 空文本剔除
  * 同一帖被标入两个区域时输出 both 标记，另生成 exclusive 版本
  * 文本以合并语料为准（merged_all_posts.csv），缺失时用旧文件文本
输出 out/labels/{ly_clean.csv, iz_clean.csv, ly_exclusive.csv, iz_exclusive.csv,
                 label_clean_summary.json}
"""
import json
import os
import re

import pandas as pd

WORK = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
BASE = r"C:\Users\12275\OneDrive\Desktop\亚文化情感分析\爬取数据"
OUT = os.path.join(WORK, "out", "labels")


def norm(s):
    return " ".join(str(s).split()) if pd.notna(s) else ""


def main():
    merged = pd.read_csv(os.path.join(WORK, "out", "merged", "merged_all_posts.csv"),
                         usecols=["part", "pid", "uid", "date", "text"],
                         dtype={"part": float, "pid": float})
    merged = merged.dropna(subset=["part", "pid"])
    merged["key"] = [(int(a), int(b)) for a, b in zip(merged["part"], merged["pid"])]
    merged["date_dt"] = pd.to_datetime(merged["date"], errors="coerce")
    text_by_key = dict(zip(merged["key"], merged["text"].astype(str)
                           .map(lambda s: " ".join(s.split()))))
    date_by_key = dict(zip(merged["key"], merged["date_dt"]))

    def load(fn, region):
        df = pd.read_excel(os.path.join(BASE, fn), usecols=["CID", "PID", "UID", "time", "Post"])
        n0 = len(df)
        df = df.dropna(subset=["CID", "PID"])
        df["key"] = [(int(a), int(b)) for a, b in zip(df["CID"], df["PID"])]
        df["text"] = df["Post"].map(norm)
        df["time"] = df["time"].astype(str)
        n_dupekey = int(df.duplicated("key").sum())
        df = df.drop_duplicates("key", keep="first")
        empty = int((df["text"] == "").sum())
        df = df[df["text"] != ""]
        # 文本替换为合并语料版本（若有）；同时记录 date
        df["in_merged"] = df["key"].map(lambda k: k in text_by_key)
        df["final_text"] = [text_by_key.get(k, t) for k, t in zip(df["key"], df["text"])]
        df["date"] = [date_by_key.get(k) or t for k, t in zip(df["key"], df["time"])]
        df["region"] = region
        print(f"[{region}] rows={n0} unique_keys={len(df) + empty} dupe_keys={n_dupekey} "
              f"empty_text_dropped={empty} kept={len(df)} in_merged={int(df['in_merged'].sum())}")
        return df

    ly = load("00Liyue.xlsx", "liyue")
    iz = load("00Inazuma.xlsx", "inazuma")
    both = set(ly["key"]) & set(iz["key"])
    ly["both"] = ly["key"].isin(both)
    iz["both"] = iz["key"].isin(both)

    out = ["key", "UID", "date", "final_text", "both", "in_merged", "time"]
    rename = {"final_text": "text", "UID": "uid"}
    ly[out].rename(columns=rename).to_csv(os.path.join(OUT, "ly_clean.csv"),
                                          index=False, encoding="utf-8-sig")
    iz[out].rename(columns=rename).to_csv(os.path.join(OUT, "iz_clean.csv"),
                                          index=False, encoding="utf-8-sig")
    ly_ex = ly[~ly["both"]]
    iz_ex = iz[~iz["both"]]
    ly_ex[out].rename(columns=rename).to_csv(os.path.join(OUT, "ly_exclusive.csv"),
                                             index=False, encoding="utf-8-sig")
    iz_ex[out].rename(columns=rename).to_csv(os.path.join(OUT, "iz_exclusive.csv"),
                                             index=False, encoding="utf-8-sig")

    def year_counts(df):
        d = pd.to_datetime(df["date"], errors="coerce")
        return {str(k): int(v) for k, v in d.dt.year.value_counts().sort_index().items()}

    summary = {
        "liyue_rows_raw": 35571,
        "inazuma_rows_raw": 32854,
        "liyue_clean": len(ly),
        "inazuma_clean": len(iz),
        "both": len(both),
        "liyue_exclusive": len(ly_ex),
        "inazuma_exclusive": len(iz_ex),
        "liyue_missing_from_merged": int((~ly["in_merged"]).sum()),
        "inazuma_missing_from_merged": int((~iz["in_merged"]).sum()),
        "liyue_by_year": year_counts(ly),
        "inazuma_by_year": year_counts(iz),
    }
    with open(os.path.join(OUT, "label_clean_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
