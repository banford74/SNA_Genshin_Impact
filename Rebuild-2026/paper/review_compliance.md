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
