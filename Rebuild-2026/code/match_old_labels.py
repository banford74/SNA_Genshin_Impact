"""match_old_labels.py
把旧语料的区域标签（00Liyue.xlsx / 00Inazuma.xlsx）按 (CID, PID)
对齐到合并语料，检查旧口径与论文 N 的关系，并对比新旧聚合的重叠。

输出：out/labels/old_label_stats.json + 控制台报告
"""
import argparse
import json
import os

import pandas as pd

WORK = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
BASE = r"C:\Users\12275\OneDrive\Desktop\亚文化情感分析\爬取数据"


def norm_key(part, pid):
    return (int(part), int(pid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=os.path.join(WORK, "out", "merged", "merged_all_posts.csv"))
    ap.add_argument("--outdir", default=os.path.join(WORK, "out", "labels"))
    args = ap.parse_args()

    old_all = pd.read_excel(os.path.join(BASE, "00genshin.xlsx"), usecols=["CID", "PID", "time"])
    old_all = old_all.dropna(subset=["CID", "PID"])
    old_all["key"] = [norm_key(c, p) for c, p in zip(old_all["CID"], old_all["PID"])]
    old_all["year"] = old_all["time"].astype(str).str.slice(0, 4)
    old_keys = set(old_all["key"])

    def load_label(fn):
        df = pd.read_excel(os.path.join(BASE, fn), usecols=["CID", "PID"])
        df = df.dropna(subset=["CID", "PID"])
        return set(norm_key(c, p) for c, p in zip(df["CID"], df["PID"]))

    ly = load_label("00Liyue.xlsx")
    iz = load_label("00Inazuma.xlsx")
    both_old = ly & iz
    print(f"old labels unique keys: liyue={len(ly)} inazuma={len(iz)} both={len(both_old)} "
          f"union={len(ly | iz)}")
    print(f"old labels found in 00genshin keys: ly={len(ly & old_keys)} "
          f"iz={len(iz & old_keys)}")

    yrs = {k: int(v) for k, v in old_all[old_all["key"].isin(ly | iz)]["year"].value_counts().items()
           if k.isdigit()}
    print("old labeled rows by year:", dict(sorted(yrs.items())))

    # 与合并语料对齐（merged_all_posts.csv 列：source,part,pid,uid,date,text,is_liyue,is_inazuma,...）
    m = pd.read_csv(args.merged,
                    usecols=["part", "pid", "date", "text", "is_liyue", "is_inazuma"],
                    dtype={"part": float, "pid": float})
    m = m.dropna(subset=["part", "pid"])
    m["key"] = [norm_key(c, p) for c, p in zip(m["part"], m["pid"])]
    m["old_ly"] = m["key"].isin(ly)
    m["old_iz"] = m["key"].isin(iz)
    m["new_ly"] = m["is_liyue"] == 1
    m["new_iz"] = m["is_inazuma"] == 1
    m["date_dt"] = pd.to_datetime(m["date"], errors="coerce")
    cutoff = pd.Timestamp("2024-03-12 23:59:59")

    def report(name, d):
        print(f"\n[{name}] N={len(d)}")
        print(f"  old-labels: ly={int(d['old_ly'].sum())} iz={int(d['old_iz'].sum())}")
        print(f"  new-keyword: ly={int(d['new_ly'].sum())} iz={int(d['new_iz'].sum())}")
        print(f"  agreement ly: only-old={int((d['old_ly'] & ~d['new_ly']).sum())} "
              f"only-new={int((d['new_ly'] & ~d['old_ly']).sum())} "
              f"both={int((d['old_ly'] & d['new_ly']).sum())}")
        print(f"  agreement iz: only-old={int((d['old_iz'] & ~d['new_iz']).sum())} "
              f"only-new={int((d['new_iz'] & ~d['old_iz']).sum())} "
              f"both={int((d['old_iz'] & d['new_iz']).sum())}")

    report("merged all", m)
    m_cut = m[m["date_dt"] <= cutoff]
    report("merged <=2024-03-12", m_cut)

    stats = {
        "old_label_counts": {"liyue_rows": 35571, "inazuma_rows": 32854,
                             "liyue_unique_keys": len(ly), "inazuma_unique_keys": len(iz),
                             "both_keys": len(both_old)},
        "old_labels_in_00genshin": {"liyue": len(ly & old_keys),
                                    "inazuma": len(iz & old_keys)},
        "old_labeled_rows_by_year": yrs,
        "merged_old_matched": {"liyue": int(m["old_ly"].sum()),
                               "inazuma": int(m["old_iz"].sum())},
        "merged_cutoff_old_matched": {"liyue": int(m_cut["old_ly"].sum()),
                                      "inazuma": int(m_cut["old_iz"].sum())},
        "merged_cutoff_new_matched": {"liyue": int(m_cut["new_ly"].sum()),
                                      "inazuma": int(m_cut["new_iz"].sum())},
        "agreement_cutoff": {
            "liyue": {"only_old": int((m_cut["old_ly"] & ~m_cut["new_ly"]).sum()),
                      "only_new": int((m_cut["new_ly"] & ~m_cut["old_ly"]).sum()),
                      "both": int((m_cut["old_ly"] & m_cut["new_ly"]).sum())},
            "inazuma": {"only_old": int((m_cut["old_iz"] & ~m_cut["new_iz"]).sum()),
                        "only_new": int((m_cut["new_iz"] & ~m_cut["old_iz"]).sum()),
                        "both": int((m_cut["old_iz"] & m_cut["new_iz"]).sum())},
        },
    }
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "old_label_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("\n[saved]", os.path.join(args.outdir, "old_label_stats.json"))


if __name__ == "__main__":
    main()
