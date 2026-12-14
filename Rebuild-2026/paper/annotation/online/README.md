# 在线标注（594 条）

三件事：把标注搬到网上（两个可选入口）、预标（LLM 先填好，人工只审）、合并回训练。

## 文件

| 文件 | 作用 |
|---|---|
| `index.html` + `app.js` + `data.json` | **GitHub Pages 版**（纯静态，开箱即用） |
| `apps_script/Code.gs` + `apps_script/Index.html` | **Google Apps Script 版**（多人/多设备实时同步到 Google Sheet） |
| `build_online.py` | 改完 `app.js`/`data.json` 后重新生成 Apps Script 版 |
| `../annotation/prelabels.json` | LLM 预标结果（人工审核时在此基础改） |
| `merge_annotations.py` | 把导出的 JSON 合并成 `sample600_filled.csv`，可直接喂 `train_bert_ja.py` |

## 路线 A：GitHub Pages（最快，5 分钟）

1. 新建（或复用）一个公开仓库，把 `index.html`、`app.js`、`data.json` 三个文件放到仓库根目录；
2. Settings → Pages → Build and deployment → Source: Deploy from a branch → 分支 `main`、目录 `/ (root)` → Save；
3. 等 1–2 分钟，访问 `https://<你的用户名>.github.io/<仓库名>/`；
4. 两个标注员各自打开同一网址，顶部选 coder1 / coder2；数据存在各自浏览器 localStorage（**换设备/清缓存前先导出**），标完点“导出 JSON”发回。

## 路线 B：Google Apps Script（推荐，数据自动进 Sheet）

1. 打开你的 Apps Script 项目（就是你发的那个），把 `apps_script/Code.gs` 全文粘进 `Code.gs`；
2. 新建 HTML 文件命名 **Index**，把 `apps_script/Index.html` 全文粘进去（这两个文件都是生成好的，不要手改）；
3. 先在编辑器里运行一次 `getSheet_`（会弹授权，允许），它会自动创建表格 `genshin-annot-594`，记下 ID（也可在脚本属性里看 `sheetId`）；
4. 部署 → 新部署 → 类型“Web 应用” → 执行身份“我” → 访问权限“任何人” → 部署，复制 `.../exec` 链接；
5. 标注员打开链接 → 选 coder → 边标边自动写 Sheet（每改一项立即同步）；
6. 管理员看进度/一致性：链接后加 `?admin=1` → 出现“管理员：导出全部 + κ”按钮；
7. 收工后在 Sheet 里筛选 `sentiment` 非空即可直接分析（列：ts, coder, cid, region, year, part, pid, sentiment, confidence, confident, emotions, note, text）。

## 预标 + 人工审（本论文采用）

预标已完成：594/594 条（10 个 LLM 分片标注后合并），存于 `../prelabels.json`。分布：neutral 323 / positive 128 / negative 143。
为免导入时弹“切换标注员”确认，另生成 `../prelabels_review_coder1.json` 与 `../prelabels_review_coder2.json`（coder 分别为 coder1/coder2，内容相同）。

人工审核流程（GitHub Pages 与 Apps Script 两版相同）：

1. 打开页面，顶部选 **coder1**（或 coder2）；
2. 点“导入”，选 `prelabels_review_coder1.json` —— 594 条全部预填（含 note）；
3. 逐条审：正确的直接按 `j`/`→` 跳过或按 `1`/`2`/`3` 再回车确认；错的改标签顺带改 note；拿不准的按 `c`（confident=false，进分歧审）；
4. 标完“导出 JSON” → `python code/merge_annotations.py 导出文件.json --out paper/annotation/sample600_filled.csv`；
5. 两人都审完才计算 κ；若只有一人审预标，报告“human–LLM agreement”，并补 100 条双人复核算 κ。
6. 预标来源：harness subagents（当前批次，`model=llm-prelabel`）或任意 OpenAI 兼容 API（`code/prelabel_cloud.py` 模板）或本地 Qwen3-VL-4B（`code/prelabel_qwen.py`，需 `D:\envs\vlm` 且 GPU 空闲）。

## 判定口径（与协议一致，写在页面上方）

- **sentiment**：整帖对游戏/区域/角色的**整体态度**（不是帖子语气强度）；
- **emotions**：只勾“词汇明确表达”的 NRC 八类，宁缺毋滥；黑话/反讽用法写进 note（错误类型学原料）；
- **confident=false**：进入分歧审，计算 κ 前先由第三人裁决；
- 每帖在 note 区可写 1 句理由（LLM 预标审核时只改错，不重写）。
