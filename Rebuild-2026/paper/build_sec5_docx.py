"""build_sec5_docx.py — 把 sec5_emotional_echoes_v2.md 转成投稿可粘贴的 docx"""
import os
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

SRC = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\paper\sec5_emotional_echoes_v2.md"
DST = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\paper\Section5-Emotional-Echoes-v2.docx"


def style_doc(doc):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    pf = st.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)


def add_table(doc, rows):
    # rows: list of list of cell strings; first row header
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 or i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(val.strip())
            run.font.size = Pt(9)
            run.font.name = "Times New Roman"
            if i == 0:
                run.bold = True
    doc.add_paragraph()


def main():
    lines = open(SRC, encoding="utf-8").read().splitlines()
    doc = Document()
    style_doc(doc)
    # 页边距
    for s in doc.sections:
        s.top_margin = Cm(2.5); s.bottom_margin = Cm(2.5)
        s.left_margin = Cm(2.6); s.right_margin = Cm(2.6)

    i = 0
    para_buf = []
    table_buf = []

    def flush_para():
        nonlocal para_buf
        if para_buf:
            text = " ".join(para_buf).strip()
            if text:
                p = doc.add_paragraph()
                # 斜体标记 *...* 简化处理
                parts = re.split(r"(\*[^*]+\*)", text)
                for part in parts:
                    if not part:
                        continue
                    if part.startswith("*") and part.endswith("*"):
                        r = p.add_run(part.strip("*"))
                        r.italic = True
                        r.font.size = Pt(9.5)
                    else:
                        p.add_run(part)
            para_buf = []

    def flush_table():
        nonlocal table_buf
        if table_buf:
            rows = []
            for ln in table_buf:
                ln = ln.strip().strip("|")
                if re.fullmatch(r"[-: |]+", ln):
                    continue
                cells = [c.strip() for c in ln.split("|")]
                rows.append(cells)
            if rows:
                add_table(doc, rows)
            table_buf = []

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            flush_para(); flush_table(); i += 1; continue
        if ln.startswith("# "):
            flush_para(); flush_table()
            h = doc.add_heading(ln[2:].strip(), level=1)
            for r in h.runs: r.font.name = "Times New Roman"; r.font.size = Pt(15); r.font.color.rgb = RGBColor(0,0,0)
            i += 1; continue
        if ln.startswith("## "):
            flush_para(); flush_table()
            h = doc.add_heading(ln[3:].strip(), level=2)
            for r in h.runs: r.font.name = "Times New Roman"; r.font.size = Pt(13); r.font.color.rgb = RGBColor(0,0,0)
            i += 1; continue
        if ln.strip().startswith("|"):
            flush_para()
            table_buf.append(ln)
            i += 1; continue
        if ln.strip() in ("---",):
            flush_para(); flush_table(); i += 1; continue
        flush_table()
        para_buf.append(ln.strip())
        i += 1
    flush_para(); flush_table()
    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
