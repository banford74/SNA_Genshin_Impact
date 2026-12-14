"""build_md_docx.py — 通用 markdown→docx（标题/段落/表格/斜体/代码行内）"""
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor


def flush_para(doc, buf):
    if not buf:
        return
    text = " ".join(buf).strip()
    if not text:
        return
    p = doc.add_paragraph()
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and part.endswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        else:
            p.add_run(part)


def build(src, dst, title_level=1):
    lines = open(src, encoding="utf-8").read().splitlines()
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    st.paragraph_format.line_spacing = 1.4
    st.paragraph_format.space_after = Pt(5)
    for s in doc.sections:
        s.top_margin = Cm(2.2); s.bottom_margin = Cm(2.2)
        s.left_margin = Cm(2.2); s.right_margin = Cm(2.2)

    i, buf, tb = 0, [], []

    def flush_table():
        nonlocal tb
        if not tb:
            return
        rows = []
        for ln in tb:
            ln = ln.strip().strip("|")
            if re.fullmatch(r"[-: |]+", ln):
                continue
            rows.append([c.strip() for c in ln.split("|")])
        tb = []
        if not rows:
            return
        ncol = max(len(r) for r in rows)
        t = doc.add_table(rows=len(rows), cols=ncol)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_i, row in enumerate(rows):
            for c_i in range(ncol):
                cell = t.cell(r_i, c_i)
                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                run = p.add_run(row[c_i] if c_i < len(row) else "")
                run.font.size = Pt(8.5)
                run.font.name = "Times New Roman"
                if r_i == 0:
                    run.bold = True
        doc.add_paragraph()

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            flush_para(doc, buf); buf = []
            flush_table()
            i += 1
            continue
        if ln.startswith("|"):
            flush_para(doc, buf); buf = []
            tb.append(ln); i += 1; continue
        if ln.startswith("## "):
            flush_para(doc, buf); buf = []; flush_table()
            h = doc.add_heading(ln[3:].strip(), level=2)
            for r in h.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(12.5); r.font.color.rgb = RGBColor(0, 0, 0)
            i += 1; continue
        if ln.startswith("# "):
            flush_para(doc, buf); buf = []; flush_table()
            h = doc.add_heading(ln[2:].strip(), level=1)
            for r in h.runs:
                r.font.name = "Times New Roman"; r.font.size = Pt(15); r.font.color.rgb = RGBColor(0, 0, 0)
            i += 1; continue
        if ln.strip() in ("---",):
            flush_para(doc, buf); buf = []; flush_table(); i += 1; continue
        flush_table()
        buf.append(ln.strip())
        i += 1
    flush_para(doc, buf); flush_table()
    doc.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
