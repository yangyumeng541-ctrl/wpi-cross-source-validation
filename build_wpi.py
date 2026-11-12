"""Build the World Patent Information submission files from manuscript_wpi.md.

Outputs (in this folder):
  WPI_manuscript_anonymized.docx   main text, no author details (double-anonymized review)
  WPI_title_page.docx              title, author, affiliation, declarations
  WPI_highlights.docx              3-5 bullets, each <= 85 characters
  Figure_1.png, Figure_2.png       separate artwork files
"""
import re
import shutil
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from latex2mathml.converter import convert as latex_to_mathml
from lxml import etree

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
FIGS = HERE / "figures_source"
XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
MML2OMML = etree.XSLT(etree.parse(str(XSL)))

# ------------------------------------------------------------------ references (Elsevier numbered style)
REFS = {
    "depaulo": "A.F. de Paulo, C.F. de Oliveira Graeff, G.S. Porto, Uncovering emerging photovoltaic technologies based on patent analysis, World Pat. Inf. 73 (2023) 102181. https://doi.org/10.1016/j.wpi.2023.102181.",
    "tseng": "F.-M. Tseng, J. Liu, E.I.N. Palma Gil, L.Y.Y. Lu, Identifying and monitoring emerging blockchain technologies using patent analysis, World Pat. Inf. 75 (2023) 102236. https://doi.org/10.1016/j.wpi.2023.102236.",
    "bae": "S. Bae, T. Kim, Patent-based indicators of technology emergence: S-curve and baseline forecasting analysis of DDR SDRAM generations using IP5 patent data, World Pat. Inf. 87 (2026) 102497. https://doi.org/10.1016/j.wpi.2026.102497.",
    "aristodemou": "L. Aristodemou, F. Tietze, The state-of-the-art on Intellectual Property Analytics (IPA): A literature review on artificial intelligence, machine learning and deep learning methods for analysing intellectual property (IP) data, World Pat. Inf. 55 (2018) 37–51. https://doi.org/10.1016/j.wpi.2018.07.002.",
    "polzlbauer": "G. Pölzlbauer, E. Auer, Applied patent mining with topic models and meta-data: A comprehensive case study, World Pat. Inf. 67 (2021) 102065. https://doi.org/10.1016/j.wpi.2021.102065.",
    "yangchen": "H. Yang, S. Chen, Industry 5.0: Life-cycle mapping of sustainable technologies using BERTopic-driven patent analytics, World Pat. Inf. 83 (2025) 102406. https://doi.org/10.1016/j.wpi.2025.102406.",
    "giuntelli": "G. Giuntelli, C. Spreafico, A. Precorvi, D. Russo, Patent intelligence in the age of AI: Unlocking strategic insights through granular classification, World Pat. Inf. 85 (2026) 102454. https://doi.org/10.1016/j.wpi.2026.102454.",
    "sun": "J. Sun, Y. Zhai, X. Lin, D. Zhang, R. Miao, M. Li, Patent-based technology opportunity identification via semantic–structural coupling entropy: A retrospective validation study of unmanned surface vehicle technologies, World Pat. Inf. 85 (2026) 102456. https://doi.org/10.1016/j.wpi.2026.102456.",
    "martinez": "C. Martínez, Patent families: When do different definitions really matter?, Scientometrics 86 (2011) 39–63. https://doi.org/10.1007/s11192-010-0251-3.",
    "rotolo":"D. Rotolo, D. Hicks, B.R. Martin, What is an emerging technology?, Res. Policy 44 (2015) 1827–1843. https://doi.org/10.1016/j.respol.2015.06.006.",
    "hsieh": "C.-H. Hsieh, C.-H. Lin, L.Y.Y. Lu, A. Contreras Cruz, T. Daim, Forecasting patenting areas with academic paper & patent data: A wind power energy case, World Pat. Inf. 78 (2024) 102297. https://doi.org/10.1016/j.wpi.2024.102297.",
    "wangwu": "G. Wang, R. Wu, A multi-source data fusion framework for emerging technology topic identification: Integrating publications, patents, and GitHub open-source data, Systems 14 (2026) 1040. https://doi.org/10.3390/systems14091040.",
    "pan": "M.-J. Pan, C.A. Randall, A brief introduction to ceramic capacitors, IEEE Electr. Insul. Mag. 26 (2010) 44–50. https://doi.org/10.1109/MEI.2010.5482787.",
    "wangchemrev": "G. Wang, Z. Lu, Y. Li, L. Li, H. Ji, A. Feteira, D. Zhou, D. Wang, S. Zhang, I.M. Reaney, Electroceramics for high-energy density capacitors: Current status and future perspectives, Chem. Rev. 121 (2021) 6124–6172. https://doi.org/10.1021/acs.chemrev.0c01264.",
    "saito": "Y. Saito, H. Takao, T. Tani, T. Nonoyama, K. Takatori, T. Homma, T. Nagaya, M. Nakamura, Lead-free piezoceramics, Nature 432 (2004) 84–87. https://doi.org/10.1038/nature03028.",
    "rodel": "J. Rödel, W. Jo, K.T.P. Seifert, E.-M. Anton, T. Granzow, D. Damjanovic, Perspective on the development of lead-free piezoceramics, J. Am. Ceram. Soc. 92 (2009) 1153–1177. https://doi.org/10.1111/j.1551-2916.2009.03061.x.",
    "sebastian": "M.T. Sebastian, R. Ubic, H. Jantunen, Low-loss dielectric ceramic materials and their properties, Int. Mater. Rev. 60 (2015) 392–412. https://doi.org/10.1179/1743280415Y.0000000007.",
    "mowery": "D. Mowery, N. Rosenberg, The influence of market demand upon innovation: A critical review of some recent empirical studies, Res. Policy 8 (1979) 102–153. https://doi.org/10.1016/0048-7333(79)90019-2.",
    "dosi": "G. Dosi, Technological paradigms and technological trajectories, Res. Policy 11 (1982) 147–162. https://doi.org/10.1016/0048-7333(82)90016-6.",
    "small": "H. Small, K.W. Boyack, R. Klavans, Identifying emerging topics in science and technology, Res. Policy 43 (2014) 1450–1467. https://doi.org/10.1016/j.respol.2014.02.005.",
    "blei": "D.M. Blei, A.Y. Ng, M.I. Jordan, Latent Dirichlet allocation, J. Mach. Learn. Res. 3 (2003) 993–1022. https://www.jmlr.org/papers/v3/blei03a.html (accessed 8 November 2026).",
    "grootendorst": "M. Grootendorst, BERTopic: Neural topic modeling with a class-based TF-IDF procedure, arXiv preprint (2022) arXiv:2203.05794. https://doi.org/10.48550/arXiv.2203.05794.",
    "reimers": "N. Reimers, I. Gurevych, Sentence-BERT: Sentence embeddings using Siamese BERT-networks, in: Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), Association for Computational Linguistics, Hong Kong, 2019, pp. 3980–3990. https://doi.org/10.18653/v1/D19-1410.",
    "mcinnes": "L. McInnes, J. Healy, J. Melville, UMAP: Uniform manifold approximation and projection for dimension reduction, arXiv preprint (2018) arXiv:1802.03426. https://doi.org/10.48550/arXiv.1802.03426.",
    "campello": "R.J.G.B. Campello, D. Moulavi, J. Sander, Density-based clustering based on hierarchical density estimates, in: J. Pei, V.S. Tseng, L. Cao, H. Motoda, G. Xu (Eds.), Advances in Knowledge Discovery and Data Mining, Springer, Berlin, 2013, pp. 160–172. https://doi.org/10.1007/978-3-642-37456-2_14.",
    "krestel": "R. Krestel, R. Chikkamath, C. Hewel, J. Risch, A survey on deep learning for patent analysis, World Pat. Inf. 65 (2021) 102035. https://doi.org/10.1016/j.wpi.2021.102035.",
    "shannon": "C.E. Shannon, A mathematical theory of communication, Bell Syst. Tech. J. 27 (1948) 379–423. https://doi.org/10.1002/j.1538-7305.1948.tb01338.x.",
    "zou": "Z. Zou, Y. Yun, J. Sun, Entropy method for determination of weight of evaluating indicators in fuzzy synthetic evaluation for water quality assessment, J. Environ. Sci. 18 (2006) 1020–1023. https://doi.org/10.1016/S1001-0742(06)60032-6.",
    "jenks": "G.F. Jenks, The data model concept in statistical mapping, Int. Yearb. Cartogr. 7 (1967) 186–190.",
    "narin": "F. Narin, K.S. Hamilton, D. Olivastro, The increasing linkage between U.S. technology and public science, Res. Policy 26 (1997) 317–330. https://doi.org/10.1016/S0048-7333(97)00013-9.",
    "velayos": "G. Velayos-Ortega, R. López-Carreño, Indicators for measuring the impact of scientific citations in patents, World Pat. Inf. 72 (2023) 102171. https://doi.org/10.1016/j.wpi.2023.102171.",
    "motohashi": "K. Motohashi, Assessment of technological capability in science industry linkage in China by patent database, World Pat. Inf. 30 (2008) 225–232. https://doi.org/10.1016/j.wpi.2007.10.006.",
    "meyer": "M. Meyer, Does science push technology? Patents citing scientific literature, Res. Policy 29 (2000) 409–434. https://doi.org/10.1016/S0048-7333(99)00040-2.",
    "priem": "J. Priem, H. Piwowar, R. Orr, OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts, arXiv preprint (2022) arXiv:2205.01833. https://doi.org/10.48550/arXiv.2205.01833.",
    "finardi": "U. Finardi, Time relations between scientific production and patenting of knowledge: The case of nanotechnologies, Scientometrics 89 (2011) 37–50. https://doi.org/10.1007/s11192-011-0443-5.",
    "ahmadpoor": "M. Ahmadpoor, B.F. Jones, The dual frontier: Patented inventions and prior scientific advance, Science 357 (2017) 583–587. https://doi.org/10.1126/science.aam9527.",
    "marx": "M. Marx, A. Fuegi, Reliance on science: Worldwide front-page patent citations to scientific articles, Strateg. Manag. J. 41 (2020) 1572–1594. https://doi.org/10.1002/smj.3145.",
    "porter": "A.L. Porter, J. Garner, S.F. Carley, N.C. Newman, Emergence scoring to identify frontier R&D topics and key players, Technol. Forecast. Soc. Change 146 (2019) 628–643. https://doi.org/10.1016/j.techfore.2018.04.016.",
    "ranaei": "S. Ranaei, A. Suominen, A. Porter, S. Carley, Evaluating technological emergence using text analytics: Two case technologies and three approaches, Scientometrics 122 (2020) 215–247. https://doi.org/10.1007/s11192-019-03275-w.",
    "shibata": "N. Shibata, Y. Kajikawa, I. Sakata, Detecting potential technological fronts by comparing scientific papers and patents, Foresight 13 (2011) 51–60. https://doi.org/10.1108/14636681111170211.",
    "visser": "M. Visser, N.J. van Eck, L. Waltman, Large-scale comparison of bibliographic data sources: Scopus, Web of Science, Dimensions, Crossref, and Microsoft Academic, Quant. Sci. Stud. 2 (2021) 20–41. https://doi.org/10.1162/qss_a_00112.",
}

HIGHLIGHTS = [
    "Publications are mapped to fixed patent topics to test cross-source signals",
    "Validation shows an apparent science lead in energy storage is misassignment",
    "A TF-IDF baseline is about as accurate as embedding mapping on the same papers",
    "Family counting removes most of a firm-held topic's patent-only emergence",
    "Core topics stay top-ranked while Jenks emerging sets shift with each choice",
]

AUTHOR = "Yuming Yang"
AFFIL = "IQRA Business School, Universiti Geomatika Malaysia, Kuala Lumpur, Malaysia"
POSTAL = "Aster Residence, Jalan Cheras Hartamas, Taman Cheras Hartamas, 56100 Kuala Lumpur, Malaysia"
EMAIL = "yangyuming541@gmail.com"
ORCID = "0009-0007-0279-7681"


# ------------------------------------------------------------------ helpers
def new_doc():
    d = docx.Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
    st = d.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.line_spacing = 2.0          # double spacing for review
    st.paragraph_format.space_after = Pt(0)
    for h, size in (("Title", 16), ("Heading 1", 13), ("Heading 2", 12)):
        hs = d.styles[h]
        hs.font.name = "Times New Roman"
        hs.font.size = Pt(size)
        hs.font.bold = True
        hs.font.italic = False
        hs.font.color.rgb = None
        rf = hs.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ("ascii", "hAnsi", "eastAsia", "cs"):
            rf.set(qn(f"w:{a}"), "Times New Roman")
        for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            rf.attrib.pop(qn(f"w:{a}"), None)
        hs.paragraph_format.space_before = Pt(12)
        hs.paragraph_format.space_after = Pt(6)
    return d


def line_numbers(d):
    sectPr = d.sections[0]._sectPr
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous")
    sectPr.append(ln)


def page_numbers(d):
    p = d.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        r = p.add_run()
        if kind:
            fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
        else:
            it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._r.append(it)


def runs(p, text, size=None):
    """*italic* and **bold** inline."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|\$[A-Za-z]_[^$]+\$)", text):
        if not part:
            continue
        if part.startswith("$"):
            base, sub = part[1:-1].split("_", 1)
            r = p.add_run(base); r.italic = True
            r = p.add_run(sub.strip("{}")); r.italic = True; r.font.subscript = True
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)


def three_line(tbl):
    n = len(tbl.rows)
    for i, row in enumerate(tbl.rows):
        for c in row.cells:
            tcPr = c._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            edges = {}
            if i == 0:
                edges = {"top": 12, "bottom": 6}
            if i == n - 1:
                edges["bottom"] = 12
            for e, sz in edges.items():
                el = OxmlElement(f"w:{e}")
                el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:color"), "000000")
                b.append(el)
            tcPr.append(b)


# ------------------------------------------------------------------ citations
order = []


def cite(m):
    keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
    nums = []
    for k in keys:
        if k not in REFS:
            raise KeyError(k)
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(map(str, nums[i:j + 1])))
        i = j + 1
    return "[" + ",".join(out) + "]"


# ------------------------------------------------------------------ manuscript
md = (HERE / "manuscript_wpi.md").read_text(encoding="utf-8")
md = re.sub(r"\[(@[^\]]+)\]", cite, md)
unused = set(REFS) - set(order)
assert not unused, unused

d = new_doc()
line_numbers(d)
page_numbers(d)
lines = md.splitlines()
i = 0
title = None
body_words = 0
in_body = False
figs = []
while i < len(lines):
    ln = lines[i].rstrip()
    if not ln:
        i += 1; continue
    if ln.startswith("# "):
        title = ln[2:]
        p = d.add_paragraph(style="Title"); runs(p, title); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif ln.startswith("## "):
        h = ln[3:]
        in_body = h[0].isdigit()
        d.add_heading(h, level=1)
        if h == "References":
            for n, k in enumerate(order, 1):
                p = d.add_paragraph()
                p.paragraph_format.left_indent = Cm(1.0)
                p.paragraph_format.first_line_indent = Cm(-1.0)
                p.add_run(f"[{n}]\t{REFS[k]}")
    elif ln.startswith("### "):
        d.add_heading(ln[4:], level=2)
    elif ln.startswith("KEYWORDS:"):
        p = d.add_paragraph(); r = p.add_run("Keywords: "); r.bold = True; p.add_run(ln.split(":", 1)[1].strip())
    elif ln.startswith("TABLE:"):
        cap = ln[6:].strip()
        rows = []
        i += 1
        while i < len(lines) and lines[i].startswith("|"):
            rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
            i += 1
        p = d.add_paragraph(); p.paragraph_format.keep_with_next = True
        m = re.match(r"(Table [A-Z0-9.]+\.)(.*)", cap)
        r = p.add_run(m.group(1)); r.bold = True; p.add_run(m.group(2))
        t = d.add_table(rows=len(rows), cols=len(rows[0]))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        # column widths follow the longest body entry (header words may wrap), 16 cm in total
        ncol = len(rows[0])
        cm_per_char = 0.2                                     # 10 pt Times, generous for bold headers
        base, want = [], []
        for b in range(ncol):
            words = [w for r in rows for w in r[b].split()] or ["x"]
            base.append(max(len(w) for w in words) * cm_per_char + 0.45)   # longest word never breaks
            want.append(max(len(r[b]) for r in rows[1:]) * cm_per_char + 0.45)
        want = [max(w, bs) for w, bs in zip(want, base)]
        if sum(want) <= 16.0:
            widths = [w * 16.0 / sum(want) for w in want]
        else:
            extra = [w - bs for w, bs in zip(want, base)]
            room = max(16.0 - sum(base), 0)
            widths = [bs + (e * room / sum(extra) if sum(extra) else 0) for bs, e in zip(base, extra)]
        for b, wcm in enumerate(widths):
            t.columns[b].width = Cm(wcm)
            for a in range(len(rows)):
                t.cell(a, b).width = Cm(wcm)
        for a, row in enumerate(rows):
            for b, v in enumerate(row):
                cp = t.cell(a, b).paragraphs[0]
                cp.paragraph_format.line_spacing = 1.0
                rr = cp.add_run(v); rr.font.size = Pt(10); rr.bold = a == 0
        three_line(t)
        d.add_paragraph()
        continue
    elif ln.startswith("!["):
        m = re.match(r"!\[(.*)\]\((.*)\)", ln)
        cap, fn = m.group(1), m.group(2)
        figs.append(fn)
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(FIGS / fn), width=Cm(15))
        p = d.add_paragraph()
        m2 = re.match(r"(Fig\. \d+\.)(.*)", cap)
        r = p.add_run(m2.group(1)); r.bold = True; p.add_run(m2.group(2))
    elif ln.startswith("$$"):
        m = re.match(r"\$\$(.*)\$\$\s*\((\d+)\)", ln)
        t = d.add_table(rows=1, cols=2)
        t.cell(0, 0).width, t.cell(0, 1).width = Cm(14), Cm(2)
        p = t.cell(0, 0).paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p._p.append(MML2OMML(etree.fromstring(latex_to_mathml(m.group(1)).encode())).getroot())
        q = t.cell(0, 1).paragraphs[0]; q.alignment = WD_ALIGN_PARAGRAPH.RIGHT; q.add_run(f"({m.group(2)})")
    elif ln.startswith("- "):
        p = d.add_paragraph(style="List Bullet"); runs(p, ln[2:])
        if in_body:
            body_words += len(ln[2:].split())
    else:
        p = d.add_paragraph(); runs(p, ln)
        if in_body:
            body_words += len(ln.split())
    i += 1

out = HERE / "WPI_manuscript_anonymized.docx"
d.save(out)
abstract = re.search(r"## Abstract\n\n(.+?)\n", md, re.S).group(1)
print("saved", out.name, "| body words (sections 1-6, no tables):", body_words,
      "| abstract words:", len(abstract.split()), "| refs:", len(order))

# figures as separate files
for n, fn in enumerate(figs, 1):
    shutil.copy(FIGS / fn, HERE / f"Figure_{n}.png")
    pdf = (FIGS / fn).with_suffix(".pdf")
    if pdf.exists():
        shutil.copy(pdf, HERE / f"Figure_{n}.pdf")       # vector version for production

# ------------------------------------------------------------------ highlights
h = new_doc()
h.add_heading("Highlights", level=1)
for b in HIGHLIGHTS:
    assert len(b) <= 85, (len(b), b)
    h.add_paragraph(b, style="List Bullet")
h.save(HERE / "WPI_highlights.docx")
print("highlights:", [len(b) for b in HIGHLIGHTS])

# ------------------------------------------------------------------ title page
tp = new_doc()
p = tp.add_paragraph(style="Title"); runs(p, title); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = tp.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run(AUTHOR); r = p.add_run("a,"); r.font.superscript = True; r = p.add_run("*"); r.font.superscript = True
p = tp.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("a"); r.font.superscript = True; p.add_run(" " + AFFIL)
for label, text in [
    ("*Corresponding author", f"{AUTHOR}, {AFFIL}. Postal address: {POSTAL}. E-mail: {EMAIL}. ORCID: https://orcid.org/{ORCID}"),
    ("Acknowledgments", "None."),
    ("Funding", "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors."),
    ("Declaration of competing interest", "The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper."),
    ("CRediT authorship contribution statement", f"{AUTHOR}: Conceptualization, Methodology, Software, Validation, Formal analysis, Data curation, Writing – original draft, Writing – review & editing, Visualization."),
]:
    p = tp.add_paragraph(); r = p.add_run(label + ": "); r.bold = True; p.add_run(text)
tp.save(HERE / "WPI_title_page.docx")
print("saved title page")
