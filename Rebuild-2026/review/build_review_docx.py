# -*- coding: utf-8 -*-
"""Build Review-advice-Genshin-affect-v1.docx (Chinese advisory report)."""
import docx
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

OUT = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\review\Review-advice-Genshin-affect-v1.docx"

doc = docx.Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10.5)
st.paragraph_format.space_after = Pt(4)


def H(txt, lvl=1):
    doc.add_heading(txt, level=lvl)


def P(txt, bold=False, italic=False):
    p = doc.add_paragraph()
    r = p.add_run(txt)
    r.bold = bold
    r.italic = italic
    return p


def B(txt):
    doc.add_paragraph(txt, style="List Bullet")


def N(txt):
    doc.add_paragraph(txt, style="List Number")


# ---------------- title ----------------
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("《Affective Interaction in Hybrid ACG Culture》修改与升级咨询报告")
r.bold = True
r.font.size = Pt(15)
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("范围：两轮期刊评审 + 导师意见逐条回应 | 代码与数据核查 | LLM 升级路线 | 投稿去向\n"
                "工作区：subculture-workspace\\ （audit\\ code\\ paper\\ review\\）  v1 · 2026-12-14")
r.font.size = Pt(9)

# ---------------- 0 verdict ----------------
H("0 总体判断", 1)
P("两轮评审的共同底色不是“方向不行”，而是“证据链没有闭合”：审稿人 2 直接拒稿的三条理由"
  "（hybrid 概念未立住、动机缺失、贡献未证明）全部可以在不新增数据的前提下通过改写解决；"
  "审稿人 1 的六条意见里，方法标签、指标缺失、区域比较缺失这三条属于硬伤，必须先修数据再改写。"
  "我们核查了仓库代码与本地结果文件后发现，当前论文的核心情感数据存在一个必须优先处理的"
  "事实问题（见第 1 节）：这既是危机也是机会——它恰好构成了你一直想做的“亚文化知识机器读不懂”"
  "这一论点的最强证据。", bold=False)
P("投稿去向建议：修完事实问题后，首选 IEEE Transactions on Games（方法+游戏双重合适，"
  "Major Revision 后重投有连续性）；Games: Research and Practice 适合作为偏文化阐释的备选；"
  "ACL 系列只在“知识注入评测+资源发布”做成独立贡献时才建议考虑（见第 3 节 D 路线）。", bold=False)

# ---------------- 1 audit ----------------
H("1 代码与数据核查结果（先于一切修改）", 1)
H("1.1 必须立即处理", 2)
N("【安全】GitHub 仓库 Sentiment Analysis-BERT/SA.py 第 5–16 行明文提交了可用的 DeepSeek API key"
  "（sk-660e…，base_url=api.deepseek.com，model=deepseek-reasoner 的测试代码块）。"
  "请立即：吊销该 key → 从仓库历史中清除（git filter-repo 或新建干净仓库重推）。")
N("【正确性】SA.py 的 sentiment_analysis() 加载的是 cl-tohoku/bert-base-japanese 的"
  "原始预训练模型（from_pretrained(\"cl-tohoku/bert-base-japanese\", num_labels=3)），"
  "从未加载 ./fine_tuned_model——分类头是随机初始化的。也就是说：按仓库代码原样运行，"
  "全部“NLP 情感结果”来自一个未训练的分类头。")
H("1.2 论文数字与结果文件的核对（audit\\recompute_stats.py + audit_results.txt）", 2)
B("卡方检验可复现：由 SA_results.xlsx（N=68,425）重算得 χ²=9285.078、Cramér's V=0.368，"
  "与论文 Table 5 完全一致 → 论文的推断统计确实建立在这份文件上。")
B("但这份文件的列联表本身被污染：Liyue 列 35,571 条帖子中 Positive 只有 27 条（0.08%），"
  "Neutral 79.87%。同一模型对 Inazuma 给出 23.38% 正例、对 Liyue 给出 0.08% 正例，"
  "同一权重不可能产生如此极端的不对称——最合理的解释是两个区域文件出自两次不同的运行"
  "（Liyue 用了带随机头的 SA.py，Inazuma 用了另一个模型），而论文在合并时未察觉。")
B("论文 Table 1 的 Liyue NLP 正类率 21.61% 无法从现有任何结果文件复现（实际 0.08%）；"
  "Inazuma 23.38% 可以精确复现（7,682/32,854）。21.61% 的来源（丢失的旧运行或誊写错误）需要在"
  "重写前查清。")
B("样本量口径不一：论文 Inazuma N=32,285；SA_results.xlsx 中 Inazuma 为 32,854 行；"
  "Inazuma_SA_results.xlsx 仅 19,998 行。三处不一致必须统一并写进 transparency table。")
B("情感词密度方法：avgEmoValues.py 用 BertTokenizer 的 wordpiece 切分后直接匹配 NRC 词表"
  "（词面），带 ## 前缀的子词与未还原原形的词不会命中 → 密度系统性低估，且不同 emotion 列的"
  "行数逐列递减（EMD_*.xlsx 各 55K 行且互不相同）。“恐惧词占最高密度”等结论对分词方式敏感，"
  "建议改用 MeCab/Fugashi 词元化+词元原形匹配后重算。")
B("SA_fine-tune.py：无验证集划分、无任何评估指标、无随机种子，1000 条训练集对 3 分类 BERT "
  "而言偏小。这正对应两位审稿人“为什么没有 precision/recall/F1”的质问——不是忘了报，"
  "是流水线里没有这一步。")
H("1.3 对论文叙事的直接影响", 2)
P("“日本玩家对两个区域都持正面态度、Inazuma 略高”这一 Table 1 叙事，目前只有 Inazuma 一侧"
  "站得住。Liyue 一侧的 21.61% 无据可查，真实文件显示模型几乎从不把 Liyue 帖判为正类。"
  "在新投稿里，要么用修好的模型重跑 Liyue（推荐，见第 3 节），要么把这件事本身写成发现："
  "通用情感模型在亚文化语料上的塌缩（ collapse-to-neutral/negative ）恰恰是本文的核心论点。")

# ---------------- 2 reviewer response ----------------
H("2 审稿意见逐条回应方案", 1)
H("2.1 硬伤类（不改不能投）", 2)
tbl = doc.add_table(rows=1, cols=3)
tbl.style = "Table Grid"
hdr = tbl.rows[0].cells
for i, h in enumerate(["意见", "回应动作", "落点"]):
    hdr[i].paragraphs[0].add_run(h).bold = True
rows = [
    ("R1-5 方法标签：'computational grounded theory' 名不副实（无开放式/主轴/选择性编码流程）",
     "全文改称 computational content analysis / computational sentiment analysis；NVivo 编码部分"
     "如实描述为 exploratory qualitative coding（说明只做了开放编码+聚类，不做理论饱和），"
     "把 grounded theory 的字样从标题、摘要、正文、关键词中全部移除",
     "标题、Abstract、§2.1、§6"),
    ("R1-5 / 导师：BERT 无验证指标",
     "用金标准 2000 条测试集报告 accuracy、macro-P/R/F1、逐类 P/R/F1、混淆矩阵；"
     "同时报告标注信度：coder–coder κ、coder–GPT-4 一致率（导师点名要求）；"
     "修复 §1.2 所列流水线问题后重跑（这是重跑的前置条件）",
     "新增 §3.0 Model validation + 混淆矩阵表"),
    ("R1-6 §5.1/5.2 与区域比较脱节：抽卡/养成泛论，没有系统的 Liyue–Inazuma 对比",
     "把 §4、§5 重构为双区域对照结构：每个主题（moe 角色 / 抽卡 / 养成）都给出"
     "Liyue vs Inazuma 的数据对照（trust-词 ↔ Liyue 官员角色表已在手；anger/fear 密度差"
     "d=0.338/0.224 已在手），让讨论只解释数据中真实出现的差异",
     "§4、§5 全部小节"),
    ("R1-3 / 导师：affect vs emotion vs sentiment 概念混用",
     "在 §1.3 开头给出操作性区分：sentiment=极性分类对象（本文测量的），emotion=离散类别词表"
     "（EmoLex 测量的），affect=理论框架（Spinoza-Deleuze-<复调> 传统，仅用于阐释层）；"
     "明确声明本文测量的是 sentiment/emotion 代理变量，affect 只进入讨论不做测量——"
     "把 Massumi 的 pre-linguistic intensity 与社交媒体情感共振明确划界",
     "§1.3 + 全文用词统一"),
    ("R1-4 / 导师：RQ 平行、RQ3 过宽",
     "改递进式：RQ1 两个区域极性与情绪词分布有何差异（描述）；RQ2 哪些情绪/强度显著区分两区域"
     "（推断，卡方+Welch 已有）；RQ3 这些差异在多大程度上可由 moe 元素与文化触发物解释"
     "（机制，用 §4/§5 的编码+密度差回答）。每个 RQ 对应一节结果，RQ1→RQ2→RQ3 层层收窄",
     "§2 结尾 + §3/§4/§5 对应"),
    ("R2-1/2/3：hybrid 未立住、动机缺失、贡献未证明",
     "引言重写为三段论：(i) 现有游戏情感研究以英语/西方平台为主，5ch 日语亚文化语料是空白；"
     "(ii) Liyue-Inazuma 是罕见的“同一游戏内双文化区”准实验设置；(iii) 本文提供该设置下的"
     "首个大规模情感测量+机制解释。hybridity 限定为 Burke 的经验研究进路，不再堆放 "
     "postcolonial 谱系",
     "§1 全部"),
    ("R1-1/2 + 导师：文献综述是清单、引文无目的",
     "按导师给的论证链重写：ACG hybridity（只留 Burke 一条经验线索）→ moe 驱动的情感消费"
     "（Azuma database consumption 作为机制假设）→ 5ch 作为可观测的话语场 → 引出双区域比较。"
     "每段文献末尾必须有一句“这与本文的关系是…”；删除与论证无关的玩家研究罗列（§1.2 大段）",
     "§1.1–1.3"),
    ("导师：transparency table",
     "新增附录表：语料构建（平台/时间窗/抓取方式）、清洗规则（去重/去广告/无效帖定义，"
     "247,000→239,438 的每一步损失）、抽样（distance sampling 3000 条的区间、GPT-4+双编码者"
     "分工、1000/2000 划分）、模型参数（版本、max_length、batch、epoch、seed）、"
     "数据集划分（训练/测试/区域筛选关键词表）",
     "新增 Appendix A"),
    ("导师：关键词 Affect; Emotion 并列",
     "关键词改为：Computational content analysis; Sentiment analysis; Emotion lexicon; "
     "ACG subculture; Genshin Impact（affect 留在理论讨论，不进关键词）",
     "关键词行"),
]
for a, b, c in rows:
    cells = tbl.add_row().cells
    cells[0].paragraphs[0].add_run(a)
    cells[1].paragraphs[0].add_run(b)
    cells[2].paragraphs[0].add_run(c)
for row in tbl.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            p.paragraph_format.space_after = Pt(2)
            for r in p.runs:
                r.font.size = Pt(9)

H("2.2 顺带修复（小但显眼）", 2)
B("§4 的\"イライラする(I like he/she so much that I toss and turn)\"是误译：イライラする"
  "意为烦躁、被惹毛。\"愤怒词表达喜爱\"的论点本身在粉圈语用里确有依据"
  "（如「イラつくほど好き」式用法），但必须换用真实例证并注明这是社区反讽/强度标记，"
  "否则会成为审稿人新靶子。这个点恰好也是第 3 节 LLM 实验的素材。")
B("Cramér's V=0.368 后的\"moderate significance, mediating variables\"表述在统计上不成立"
  "（V 只量关联强度，不证中介），改为\"moderate association; mediators hypothesized, tested in §4\"。")
B("247,000→239,438 的清洗口径、distance sampling 三个区间的合理性（为何取 1001-2000 等"
  "三个窗口）需要一句话论证，避免\"选择性抽样\"质疑。")

# ---------------- 3 LLM route ----------------
H("3 升级路线：把亚文化知识交给机器（回应你的核心问题）", 1)
P("你问“基于真值做优化，还是交给现有的 LLM base model（qwen-3-VL-flash）”——"
  "这两条不是二选一，正确的结构是三层混合，且每一层都直接变成论文的一个小节：", bold=False)

H("路线 A：修好并守住经典基线（真值微调，必须做）", 2)
B("用现有 1000 条标注 + 2000 条测试集，重训 BERT：固定 seed、留出 dev、网格搜索 lr/epoch，"
  "报告全套指标+混淆矩阵（审稿人的硬要求，也是后面一切对比的地板）。")
B("代价低（单卡几小时），产出是一张放哪都行的 validation 表。")

H("路线 B：亚文化知识注入的 LLM 分析器（论文的新贡献主体）", 2)
B("不是“换个模型再跑一遍”，而是把亚文化知识显式注入：构造一个 5ch/ACG 语用知识库"
  "（glossary）：社区黑话（prpr、orz、リセマラ、最高）、角色昵称（凝冰渡海真君/中国真君等）、"
  "元素与抽卡术语、反讽/强度用法（イライラする的爱称用法）、moe 元素词表——"
  "这些素材论文 §4/§6 的编码表里已经有雏形。")
B("注入方式按成本递增试三档：① system prompt 知识卡（零成本）；② few-shot（从金标准里选"
  "每类 8–16 条典型含黑话样本）；③ 检索注入（对每帖先检索 glossary 命中项再作答）。"
  "qwen-3-VL-flash 的语言塔可以直接用；但纯文本语料用文本版 qwen 更省——VL 留给以后"
  "角色立绘/截图/直播画面的多模态扩展（可以在 discussion 里画一个大饼）。")
B("输出结构化：{sentiment: …, emotions: [...], subculture_terms_hit: [...], "
  "irony_or_intensifier: true/false, rationale: …}——rationale 同时就是定性编码材料，"
  "一举两得。")

H("路线 C：真值锚定的蒸馏 / 主动学习（连接 A 与 B，也是方法论卖点）", 2)
B("用 B 路线的 glossary-LLM 对全量 24 万帖伪标注 → 人只审“LLM 与 BERT 分歧”的样本"
  "（预计 5–10%）→ 分歧样本进金标准，回灌 BERT。")
B("这给论文一个干净的方法故事：知识注入的 LMM 负责理解亚文化，真值锚定负责防止 LLM 自由发挥，"
  "BERT 负责可复现的规模化。三个系统在同一条 2000 条测试集上比较，出的就是“机器能否读懂"
  "亚文化”的定量答案。")

H("把“机器读不懂亚文化”做成核心结果（这是你一直想要的）", 2)
B("错误类型学表：行 = 亚文化现象类别（黑话、反讽强度、角色昵称指代、抽卡焦虑语用、"
  "谐音/省略），列 = 三系统（BERT / 零样本 LLM / 知识注入 LLM），格子 = 该类错误率。"
  "预期模式：BERT 在黑话/反讽上塌，零样本 LLM 在角色昵称上错，注入后大幅修复——"
  "这一张表就是论文对 computational communication 方法的贡献。")
B("已有旁证可以直接进正文：Liyue 语料 0.08% 正类率的塌缩（§1.2）、fear/anger 词最高密度"
  "与社区正用之间的矛盾（§3.1 自己已承认）、イライラする误译（§4）。新实验把这三处"
  "“作者口头承认”升级为“系统测量”。")

H("与 GSCS 工作的复用", 2)
B("GSCS 项目（REPORT-preformat-en-v0.5.docx，八页 ACL 版）已经趟过的路直接搬："
  "dev-frozen 规则修复流程（类别失衡下最大收益）、label 采样协议、"
  "“LLM 无轨迹不输出”的两段式设计。这两篇可以互相引用形成方法线。")

# ---------------- 4 priorities ----------------
H("4 重写优先级与工作顺序", 1)
N("P0（本周）：吊销并清除泄漏的 API key；查清 Liyue 21.61% 的来源；决定 Liyue 结果"
  "重跑还是改叙事（建议重跑，用路线 C 的第一批人工分歧审核顶上）。")
N("P1（主体工作）：路线 A 训练+指标表 → 路线 B 三档注入实验 → 错误类型学表；"
  "同步按 §2.1 表格逐条改写正文（标签、RQ、文献、双区域结构、概念界定、transparency 附录）。")
N("P2（投稿前）：全文统一 affect/emotion/sentiment 用词；图 1 方法图重画（去掉 grounded "
  "theory 字样，加入三条路线）；附录放 glossary 与 prompt 模板（也方便以后投资源 track）。")
P("venue 最终建议：IEEE Transactions on Games（重投，Major Revision 连续性最好，"
  "方法+领域双匹配）；若路线 B 的错误类型学表足够强，可另切一篇短文投 ACL/EMNLP 的 "
  "resource 或 findings（发布 glossary+金标准）。Games: Research and Practice 留作"
  "偏文化阐释的备选。", bold=False)

doc.save(OUT)
print("saved", OUT)
