"""Pour the generic manuscript export into the official Systems (MDPI) Word template.

Usage:
    python build_mdpi_docx.py <generic.docx> <template.dot> <figures_dir> <out.docx>
"""
import copy
import re
import sys
import zipfile
from pathlib import Path

import docx
from docx.enum.text import WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm
from docx.table import Table
from docx.text.paragraph import Paragraph
from latex2mathml.converter import convert as latex_to_mathml
from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
GEN, TPL, FIGS, OUT = (Path(a) for a in sys.argv[1:5])
XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
MML2OMML = etree.XSLT(etree.parse(str(XSL)))

# ---------------------------------------------------------------- template as a document
tmp = OUT.with_suffix(".tmp.docx")
zin = zipfile.ZipFile(TPL)
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename == "[Content_Types].xml":
            data = data.replace(b"wordprocessingml.template.main+xml", b"wordprocessingml.document.main+xml")
        zout.writestr(item, data)
doc = docx.Document(tmp)
gen = docx.Document(GEN)
body = doc.element.body
T = list(body.iterchildren())          # template elements, indexed as in the dump
P = lambda i: Paragraph(T[i], doc)


def set_text(par, parts):
    """parts: list of (text, dict(bold, italic, superscript)). Keeps paragraph style."""
    for r in list(par.runs):
        r._r.getparent().remove(r._r)
    for text, fmt in parts:
        run = par.add_run(text)
        run.bold = fmt.get("bold")
        run.italic = fmt.get("italic")
        if fmt.get("sup"):
            run.font.superscript = True
        if fmt.get("sub"):
            run.font.subscript = True


def runs_of(gp):
    """Formatting-preserving runs from a generic paragraph."""
    out = []
    for r in gp.runs:
        if r.text:
            out.append((r.text, {"bold": r.bold, "italic": r.italic}))
    return out


SUBS = [(r"N_k,t", "N", "k,t"), (r"c_i", "c", "i")]


def with_subscripts(parts):
    """Turn plain-text N_k,t and c_i into italic letters with subscripts."""
    res = []
    for text, fmt in parts:
        pat = re.compile("|".join(re.escape(s[0]) for s in SUBS))
        pos = 0
        for m in pat.finditer(text):
            res.append((text[pos:m.start()], fmt))
            base, sub = next((b, s) for k, b, s in SUBS if k == m.group(0))
            res.append((base, {**fmt, "italic": True}))
            res.append((sub, {**fmt, "italic": True, "sub": True}))
            pos = m.end()
        res.append((text[pos:], fmt))
    return [(t, f) for t, f in res if t]


# ---------------------------------------------------------------- front matter
G = list(gen.element.body.iterchildren())
GP = lambda i: Paragraph(G[i], gen)
title = GP(0).text
set_text(P(0), [("Article", {})])
set_text(P(1), [(title, {})])
set_text(P(2), [("Yuming Yang ", {}), ("1,", {"sup": True}), ("*", {"sup": True})])
set_text(P(4), [("1", {"sup": True}), ("\tIQRA Business School, Universiti Geomatika Malaysia, Kuala Lumpur, Malaysia; yangyuming541@gmail.com", {})])
set_text(P(6), [("*", {}), ("\tCorrespondence: yangyuming541@gmail.com", {})])
body.remove(T[5])                                   # second affiliation not needed
body.remove(T[8])                                   # template instructions under Highlights
set_text(P(10), runs_of(GP(4))); set_text(P(11), runs_of(GP(5)))
set_text(P(13), runs_of(GP(7))); set_text(P(14), runs_of(GP(8)))
set_text(P(16), runs_of(GP(10)))
kw = GP(11).text.split(":", 1)[1].strip()
set_text(P(17), [("Keywords: ", {"bold": True}), (kw, {})])

# keep the publisher's note and section properties; drop the template's sample body
anchor = T[108]
for el in T[19:108]:
    body.remove(el)

# grab reusable template pieces before they are gone from the tree
EQ_TABLE = copy.deepcopy(T[59])


def new_par(style, parts=None):
    p = doc.add_paragraph(style=style)
    anchor.addprevious(p._p)
    if parts:
        set_text(p, parts)
    return p


def equation(latex, number):
    tbl = copy.deepcopy(EQ_TABLE)
    anchor.addprevious(tbl)
    t = Table(tbl, doc)
    cell_eq, cell_no = t.rows[0].cells
    p_eq = cell_eq.paragraphs[0]
    for child in list(p_eq._p):
        if child.tag != qn("w:pPr"):
            p_eq._p.remove(child)
    mml = etree.fromstring(latex_to_mathml(latex).encode())
    omml = MML2OMML(mml).getroot()
    p_eq._p.append(omml)
    p_no = cell_no.paragraphs[0]
    set_text(p_no, [(f"({number})", {})])


def fit_columns(t, gt, total_cm):
    """Column widths proportional to the longest text in each column (bounded)."""
    cols = len(gt.columns)
    texts = [[r.cells[j].text for r in gt.rows] for j in range(cols)]
    cw = 0.2                                            # cm per character at table font size
    need = [cw * max(len(s) for s in col) + 0.4 for col in texts]            # one line per cell
    # never break a single word; bold header words run wider than body words
    word = lambda strings: max((len(w) for s in strings for w in s.split()), default=0)
    least = [max(1.3, 0.25 * word(col[:1]) + 0.45, cw * word(col[1:]) + 0.4) for col in texts]
    if sum(need) <= total_cm:
        cm = [n * total_cm / sum(need) for n in need]
    elif sum(least) >= total_cm:
        cm = [m * total_cm / sum(least) for m in least]
    else:
        spare = total_cm - sum(least)
        slack = [n - m for n, m in zip(need, least)]
        cm = [m + s * spare / sum(slack) for m, s in zip(least, slack)]
    widths = [Cm(c) for c in cm]
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = tblPr.find(qn("w:tblLayout"))
    if layout is None:
        layout = etree.SubElement(tblPr, qn("w:tblLayout"))
    layout.set(qn("w:type"), "fixed")
    grid = t._tbl.tblGrid
    for j, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[j].twips)))
    for row in t.rows:
        for j, cell in enumerate(row.cells):
            cell.width = widths[j]


def table_from(gt, caption_parts):
    new_par("MDPI_4.1_table_caption", caption_parts)
    rows, cols = len(gt.rows), len(gt.columns)
    t = doc.add_table(rows=rows, cols=cols)
    anchor.addprevious(t._tbl)
    try:
        t.style = doc.styles["MDPI_4.1_three_line_table"]
    except KeyError:
        pass
    for i, row in enumerate(gt.rows):
        for j, cell in enumerate(row.cells):
            tgt = t.cell(i, j).paragraphs[0]
            tgt.style = doc.styles["MDPI_4.2_table_body"]
            parts = runs_of(cell.paragraphs[0]) or [("", {})]
            if i == 0:
                parts = [(tx, {**f, "bold": True}) for tx, f in parts]
            set_text(tgt, parts)
    fit_columns(t, gt, 17.0 if cols >= 4 else 13.5)


def figure(path, caption_parts):
    p = new_par("MDPI_5.2_figure")
    p.add_run().add_picture(str(path), width=Cm(13.5))
    new_par("MDPI_5.1_figure_caption", caption_parts)


def bold_label(parts):
    """'Figure 1. text' / 'Table 1. text' with the label bold."""
    text = "".join(t for t, _ in parts)
    m = re.match(r"((?:Figure|Table) A?\d+\.)\s*(.*)", text, re.S)
    return [(m.group(1) + " ", {"bold": True}), (m.group(2), {})] if m else parts


# ---------------------------------------------------------------- main body
LATEX = {
    1: r"G_k = \frac{1}{T-1}\sum_{t=2}^{T}\frac{N_{k,t}-N_{k,t-1}}{N_{k,t-1}+1}",
    2: r"N_k = \frac{1}{n_k}\sum_{i=1}^{n_k} t_i",
    3: r"C_k = \frac{\sum_{t=2}^{T}\min(N_{k,t},N_{k,t-1})}{\sum_{t=1}^{T}N_{k,t}}",
    4: r"I_k = \frac{1}{n_k}\sum_{i=1}^{n_k}\log(1+c_i)",
}
fig_no = 0
eq_done = False
i = 12                                              # "1. Introduction"
pending_caption = None
in_refs = False
while i < len(G):
    el = G[i]
    tag = el.tag.split("}")[1]
    if tag == "sectPr":
        break
    if tag == "tbl":
        gt = Table(el, gen)
        if pending_caption is None:                 # abbreviations table has no caption
            t = doc.add_table(rows=len(gt.rows), cols=len(gt.columns))
            anchor.addprevious(t._tbl)
            for r_i, row in enumerate(gt.rows[1:]):        # MDPI abbreviation lists: no header, no rules
                for c_i, cell in enumerate(row.cells):
                    tp = t.cell(r_i, c_i).paragraphs[0]
                    tp.style = doc.styles["MDPI_4.2_table_body"]
                    tp.alignment = 0
                    set_text(tp, runs_of(cell.paragraphs[0]))
            t._tbl.remove(t.rows[-1]._tr)                  # one row fewer without the header
            fit_columns(t, gt, 13.5)
        else:
            table_from(gt, pending_caption)
            pending_caption = None
        i += 1
        continue
    gp = Paragraph(el, gen)
    style, text = gp.style.name, gp.text.strip()
    has_img = bool(el.findall(".//" + qn("w:drawing")))
    if has_img:
        fig_no += 1
        name = {1: "Figure1_framework.png", 2: "Figure2_lead_lag.png"}[fig_no]
        # skip the provenance line; the caption paragraph follows it
        cap = Paragraph(G[i + 2], gen)
        figure(FIGS / name, bold_label(runs_of(cap)))
        i += 3
        continue
    if style == "Code":
        if not eq_done:
            for n, lx in LATEX.items():
                equation(lx, n)
            eq_done = True
        i += 1
        continue
    if not text:
        i += 1
        continue
    if style == "Heading 2":
        in_refs = text == "References"
        if text.startswith("Appendix A"):
            text = "Appendix A"
        new_par("MDPI_2.1_heading1", [(text, {})])
    elif style == "Heading 3":
        text = re.sub(r"^(\d+\.\d+)\s", r"\1. ", text)
        new_par("MDPI_2.2_heading2", [(text, {})])
    elif style == "List Paragraph":
        new_par("MDPI_8.1_references" if in_refs else "MDPI_3.8_bullet", runs_of(gp))
    elif re.match(r"^(Table A?\d+)\.", text):
        pending_caption = bold_label(runs_of(gp))
    elif text.startswith("Abbreviations:"):
        new_par("MDPI_2.1_heading1", [("Abbreviations", {})])
        new_par("MDPI_3.2_text_no_indent", [("The following abbreviations are used in this manuscript:", {})])
    elif re.match(r"^(Supplementary Materials|Author Contributions|Funding|Institutional Review Board Statement|Informed Consent Statement|"
                  r"Data Availability Statement|Acknowledgments|Conflicts of Interest):", text):
        new_par("MDPI_6.2_back_matter", runs_of(gp))
    else:
        new_par("MDPI_3.1_text", with_subscripts(runs_of(gp)))
    i += 1

doc.save(OUT)
tmp.unlink()
print("saved", OUT)
