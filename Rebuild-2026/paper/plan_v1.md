# 真值、模型质量门与审稿合规总表（v1）

**一句话结论**：旧稿 3000 条标注与旧 fine-tuned 权重均不可得（本地 / GitHub / HuggingFace 缓存三处均无），金标准必须重建；重建方案、标注器、训练与质量门脚本已就绪，等 594 条人工标注即可跑通。

# 审稿意见—新稿对应总表（Compliance Matrix v1）

状态图例：✅ 已在新稿/材料中落实 · 🟡 部分落实（需补实验/数据）· ⬜ 待写

## A 导师（Liu）意见

| # | 意见 | 新稿落点 | 状态 |
|---|---|---|---|
| A1 | 方法名称改为 computational content analysis / computational sentiment analysis，去掉 grounded theory | 标题、Abstract、§3.1、§7 | 🟡 待全文替换 |
| A2 | 报告 BERT 的 accuracy / precision / recall / F1（validation 指标） | §3.5 质量门 + 混淆矩阵；协议 v1 §4 | 🟡 流水线就绪，等金标准 |
| A3 | 标注信度：人工一致性、人机一致性 | 协议 §3（双人 κ + LLM 预标 κ） | ⬜ 需人标 |
| A4 | transparency table（corpus construction, cleaning, model params, split） | Appendix A；语料数字已定（346,258/23,756/20,648） | ✅ 主体数字就绪 |
| A5 | affect / emotion / sentiment 概念区分并贯穿全文 | §1.3 操作定义（sentiment=极性、emotion=离散类别、affect=理论框架） | ✅ 已写 |
| A6 | 文献综述从“清单”改为论证链（ACG hybridity → moe 情感消费 → 5ch 可观测场 → 双区域比较） | §1.1–1.3 | ⬜ 待重写 |
| A7 | RQ 递进（RQ1 描述差异 → RQ2 哪些情绪/强度区分 → RQ3 moe 与文化触因解释） | §1.4 RQ 部分 | ⬜ 待重写 |
| A8 | 关键词不要 Affect; Emotion 并列 | 关键词行 | ⬜ 待改 |

## B 审稿人 1（Major Revision）

| # | 意见 | 新稿落点 | 状态 |
|---|---|---|---|
| B1 | 文献综述是清单、引文无目的 | §1 按论证链重写，每段结尾“与本文关系” | ⬜ |
| B2 | affect（Spinozan/Deleuzian）与 social media 情绪共振概念混用 | §1.3 明确本文测量 sentiment/emotion 代理，affect 只作解释框架 | ✅ 已写 |
| B3 | RQ 平行而非递进 | 同 A7 | ⬜ |
| B4 | 方法标签名不副实（无 open/axial/selective coding） | NVivo 部分改称 exploratory qualitative coding；全文去 grounded theory | 🟡 |
| B5 | 缺 BERT 的 precision/recall/F1 | 同 A2 | 🟡 |
| B6 | §5.1/§5.2 抽卡/养成泛论，与“双区域对比”脱节 | 新 §5 改为双区域对照（EWD/VAD/极化），§6 机制解释 | ✅ §5 已重写 |
| B7 | 结论/贡献未证明 | §7 明确“知识注入 + 金标准 + 错误类型学”的贡献句 | ⬜ |
| B8 | 文本与结论不一致（讨论里区域对比不足） | 新 §5 数据驱动，逐条对齐 | ✅ |

## C 审稿人 2（Reject）

| # | 意见 | 新稿落点 | 状态 |
|---|---|---|---|
| C1 | ACG hybridity 未讲清 | §1.1 以 Burke 经验进路限定 hybridity，删除后殖民谱系堆砌 | ⬜ |
| C2 | 引言是主题清单、动机缺失 | 引言重写为三段论（现有研究偏西方/英文 → 5ch 日语亚文化语料空白 → 双区域准实验设计） | ⬜ |
| C3 | 无 gap 识别 | 引言第三段明确 gap 与本文类型（首个大规模情感测量+机制解释） | ⬜ |

## D 用户追加要求（2026-12-14）

| # | 要求 | 落点 | 状态 |
|---|---|---|---|
| D1 | 亚文化学习后 accuracy 是否过关（先保证模型质量再做分析） | 质量门协议 v1 §4；训练脚本 `train_bert_ja.py` | 🟡 冒烟中 |
| D2 | 真值/金标准 | 重建方案（协议 §1–§3）+ `sample600.csv` | 🟡 抽样完成，待标注 |
| D3 | 新 §5 按新结果重写 | `Section5-Emotional-Echoes-v2.docx` | ✅ |
| D4 | 时间窗方案（全档 + 区域富集期） | §5.1 | ✅ |

## E 待补实验清单（模型质量门通过后才允许区域结论入库）

1. 金标准 594 条双标 + κ。
2. BERT 基线：train/dev/test，报告 accuracy/macro-F1/混淆矩阵（脚本已就绪）。
3. 知识注入三档（system prompt 词卡 / few-shot 8–16 例 / glossary 检索命中）在同一测试集对比。
4. 错误类型学表：黑话、反讽/强度、昵称、抽卡语用 × {BERT, 零样本 LLM, 注入 LLM}。
5. 旧 fine-tuned 模型不可用 → 新模型取代；transparency 表登记 seed/epoch/lr/max_len。


---

# 标注重建与模型质量门（Annotation Protocol v1）

状态：2026-12-14 ｜ 适用：新论文 §3（研究设计）与 §5（分析）的前置条件

## 0 为什么不沿用旧标注

- 旧稿 3000 条人工/LLM 标注：本地桌面目录、GitHub 仓库、HuggingFace 缓存均未找到原始标注文件（只有结果 xlsx）。
- 旧 fine-tuned 模型权重不在本机：`~/.cache/huggingface/hub/models--fine_tuned_model` 为空目录，仓库中 `fine_tuned_model` 路径从未被 `SA.py` 加载。
- 结论：金标准必须重建。重建本身就是审稿人 R1-5 与导师“标注准确率/人机一致性”要求的直接回应。

## 1 抽样

- 抽样框：新语料中已区域归一的 exclusive 集合（Liyue 23,756 / Inazuma 20,648）。
- 分层：区域(2) × 年份(2021/2022/2023) × 词表极性(pos/neu/neg, 3) = 18 格 × 33 帖 = 594 帖（`sample600.csv`）。
- 词表极性只用于分层与“LLM vs 人工”分歧分析，**不作为金标准**。
- 文件：`paper/annotation/sample600.csv`（文本 + 空标签列）、`sample600_labeling.html`（离线标注器，导出 `labels600.json`）。

## 2 编码手册（判定单位：整帖）

**sentiment（必选，3 类）**
- pos：整帖对游戏内容（区域/角色/剧情/抽卡/美术）的整体态度为欣赏、期待、喜爱、肯定；
- neg：整体为不满、抱怨、愤怒、失望、嘲讽；
- neu：事实陈述、提问、信息交换、列举，无明确褒贬。
- 特殊情形：引用/回复帖以对原文的态度为准；一句话混褒贬以“说话人自身立场”为准；纯表情/颜文字按字面意图判定。

**emotion（可选，8 类 NRC 类别）**：anger / anticipation / disgust / fear / joy / sadness / surprise / trust —— 只标“最突出的一个”，用于检查模型是否把亚文化正用（如「イライラする」表喜爱）误判为 anger。**这一列是错误类型学的原料。**

**confidence**：3=确定，2=有把握，1=勉强；1 分条目进入争议池。

## 3 标注流程与信度

1. 双人独立标 594 条（若只有一名标注员，则用“模型预标 + 人工逐条确认/否决”替代，并如实报告）。
2. 报告：coder–coder Cohen's κ（或百分比一致率）；分歧条目协商后形成金标准。
3. 若采用 LLM 预标：**先验证，再使用**——在 200 条人工已标样本上报告 LLM 与人工的一致率与 Cohen's κ；κ<0.6 的类别不得直接用于主分析。
4. 期望报告：κ、准确率、每类 P/R/F1、混淆矩阵、人机分歧清单（附例）。

## 4 模型质量门（先过门，再做区域结论）

- 训练/验证/测试 = 415/89/90（7:1.5:1.5，固定 seed 0；金标准到位前只跑词表弱标签冒烟，结果不进论文）。
- **门槛**：测试集 accuracy ≥ 0.75 且 macro-F1 ≥ 0.70 且每类 recall ≥ 0.60。
- 未过门：不得用模型输出做区域比较；只能报告“模型未达标 + 错误分析”。
- 过门后：基线 BERT → 亚文化知识注入（glossary/few-shot/检索三档）→ 在**同一测试集**上比较 accuracy/macro-F1/每类 recall，报告错误类型学表（黑话、反讽/强度词、角色昵称、抽卡用语）。

## 5 与审稿意见的对应

| 审稿人要求 | 本协议落点 |
|---|---|
| R1-5 / 导师：BERT 的 accuracy、P/R/F1、混淆矩阵 | §4 质量门 + 报告清单 |
| 导师：人工标注一致性、人机一致性 | §3 双人 κ + LLM 预标 κ |
| 导师：transparency table | 抽样与标注流程全部参数登记 |
| 用户：亚文化学习后 accuracy 是否过关 | §4 门槛与对比实验 |


---

## 附：模型流水线冒烟结果（2026-12-14）

- 脚本：	rain_bert_ja.py，模型 cl-tohoku/bert-base-japanese（本机缓存加载），7:1.5:1.5 划分，seed=0，1 epoch。
- 弱标签冒烟（词表极性当标签，**结果不得进论文**）：测试集 accuracy=0.348、macro-F1=0.283，质量门 **FAIL**——与预期一致（弱标签本身噪声大、仅 1 epoch）。
- 流水线本身已验证：训练→验证→测试→混淆矩阵→指标 JSON→模型保存全部打通；换金标准后同一命令重跑即可出正式指标。

