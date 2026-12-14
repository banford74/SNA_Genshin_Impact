# subculture-workspace

《Affective Interaction in Hybrid ACG Culture》修改与升级工作区（从 OneDrive 桌面
“亚文化情感分析”文件夹独立出来；原始数据不复制、原地引用）。

## 结构

- `audit/recompute_stats.py` — 核心数字复核脚本（SA_results 三件套的标签分布、
  χ²/Cramér's V 重算、论文 Table 1 正类率核对）。运行 `--save` 追加 `audit_results.txt`。
- `audit/audit_results.txt` — 2026-12-14 首轮复核输出（χ²=9285.078 与论文一致；
  Liyue 21.61% ***MISMATCH***，实际 0.08%）。
- `paper/Full Paper.txt` / `paper/paper_paras.txt` — 论文全文提取（215 段）。
- `review/Review-advice-Genshin-affect-v1.docx` — 咨询报告 v1（审稿意见逐条回应 +
  代码数据核查 + LLM 升级路线 A/B/C + 优先级）。
- `review/build_review_docx.py` — 报告生成脚本（改文字后重跑即可再生成 docx）。
- `code/` — 爬取与语料重建代码（见下）。

## 语料重建（2026-12-14）

5ch fate.5ch.io（board gamef）全量重爬 + 与旧语料合并：

- `code/crawl_threads.py` / `crawl_ids.py` — 链式全量爬取（fate.5ch.io/test/read.cgi/gamef/…）。
- `code/kako_enum.py` — 从 kako 过去ログ枚举旧线程（2024 前）。
- `code/gap_analysis.py` — 对比链爬 parts 与 KAKO parts，找出缺口线程。
- `code/aggregate_regions.py` — 按关键词聚合璃月/稻妻（regions.py 词表）。
- `code/merge_corpus.py — 新爬取（权威）+ 旧语料 gap parts（229..248）合并去重。
- `code/match_old_labels.py` — 旧区域标签（00Liyue/00Inazuma）按 (CID,PID) 对齐核对。

产物（`code/out/`）：

- `crawl/all_posts.csv` + `crawl/stats.json` — 新爬取 346,258 帖，360 线程，parts 1..370，
  2020-09-22 ~ 2026-12-14；`crawl/raw/` 每线程原始 JSONL；`crawl/threads.csv` 线程清单。
- `kako/genshin_threads.json` — KAKO 枚举到的 271 个原神线程。
- `merged/merged_all_posts.csv`（362,129 帖，含旧语料 229..248 段）+ `merge_stats.json`。
  - 子集 ≤2024-03-12：242,921 帖（论文旧语料 239,438 帖的完整版，旧爬取缺每楼前 20 楼）。
  - 已知缺口（两套来源都没有）：parts 28/41/139/171/200 整楼缺失（旧语料 CID 同样缺这些值），
    parts 312/313 在 fate 镜像 404，part 370 仍在持续更新（爬取时 209 帖）。
- `labels/old_label_stats.json` — 旧标签统计（见下）。

### 旧区域标签核对（重要）

- 00Liyue.xlsx 35,571 行 → **唯一 (CID,PID) 只有 29,638**；00Inazuma 32,854 行 → 26,530；
  两者交集 5,882 帖（同一帖被标了双区域）；union 50,286。
- 论文 Table 1 的 N=35,572/32,285 是**行数**，含重复；新论文的 transparency 表必须披露。
- 新关键词聚合（全量）：Liyue 30,648 / Inazuma 26,925（其中 both 6,161），与旧唯一键
  规模接近（+1,010/+395），但两套口径重合仅约 2/3（ly: both 20,419 / only-old 9,219 /
  only-new 10,229），说明旧关键词表更宽、两边各缺对方部分词条。截止 2024-03-12 的子集：
  新口径 ly=22,800 / iz=20,374；旧标签 ly=29,638 / iz=26,530（旧标签全部落在截止日内）。

## 原始数据引用路径（勿在此处复制）

- `C:\Users\12275\OneDrive\Desktop\亚文化情感分析\统计分析\` — SA_results.xlsx 等结果文件
- `C:\Users\12275\OneDrive\Desktop\亚文化情感分析\情感分析\` — EmotionDynamics 情感词库分析
- `C:\Users\12275\OneDrive\Desktop\亚文化情感分析\爬取数据\` — 5ch 原始爬取（~250 文件）
- GitHub: https://github.com/banford74/SNA_Genshin_Impact （API key 已删除，git 历史仍需清理）

## 首要待办（P0）

1. 清理 GitHub 仓库 git 历史中的 API key 残留（force push 干净历史）。
2. 查清论文 Table 1 Liyue NLP 正类率 21.61% 的来源（现有文件无法复现，实际 0.08%）。
3. 决定最终语料口径：用旧标签（29,638/26,530 唯一键）还是新关键词（30,648/26,925），
   或合并两套并公开词表；之后按要求重跑情感分析。
