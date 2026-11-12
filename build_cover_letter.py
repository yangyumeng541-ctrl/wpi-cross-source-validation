"""Cover letter for the World Patent Information submission."""
import sys
from pathlib import Path

import docx
from docx.shared import Cm, Pt

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent

TITLE = ("Cross-source validation of patent-based emerging technology identification: Evidence from electronic "
         "ceramics")
PARAS = [
    "12 November 2026",
    "The Editors\nWorld Patent Information",
    "Dear Editors,",
    f"I am pleased to submit the manuscript entitled “{TITLE}” for consideration as a research paper in "
    "World Patent Information.",
    "Patent analysts increasingly add scientific publications to patent data when they identify emerging "
    "technologies. This manuscript asks whether the resulting changes in technology intelligence reflect real "
    "differences between science and technology, or artefacts of how publications are aligned with patent topics, "
    "how the two sources are combined and how patents are counted. Using 21,499 invention patents on electronic "
    "ceramics (2005–2023), it derives 22 technology topics with BERTopic, maps 19,683 OpenAlex publications onto "
    "these fixed patent topics, validates a stratified sample of the assignments manually and benchmarks the mapping "
    "against a TF-IDF baseline.",
    "The manuscript offers three points of interest to readers of World Patent Information. First, patent text "
    "analysis: the patent taxonomy stays fixed, so results remain readable as patent technologies with identifiable "
    "applicants and IPC groups. Second, cross-source validation: manual coding shows that two-thirds of assignments "
    "fall in the correct topic and nearly all others in an adjacent one; a TF-IDF baseline is about as accurate on the "
    "same publications; and an apparent three-year science lead in dielectric energy storage turns out to be an "
    "assignment artefact. Third, reliability of technology intelligence: adding publications moves firm-held "
    "capacitor-composition topics down the ranking and university-driven material systems up, but family-level "
    "counting alone removes most of the patent-only lead of the top firm-held topic, and Jenks-based emerging sets "
    "change with the combination rule, the mapping and the counting unit, while the ranks of five core topics do not. "
    "Section 5.3 turns these results into checks for patent landscaping and technology scouting.",
    "The manuscript builds on recent work in this journal on patent-based detection of emerging technologies "
    "(de Paulo et al., 2023; Tseng et al., 2023; Bae and Kim, 2026), BERTopic-based and AI-based patent analytics "
    "(Yang and Chen, 2025; Giuntelli et al., 2026), retrospective validation of patent-based opportunity "
    "identification (Sun et al., 2026) and the combination of academic papers with patent data (Hsieh et al., 2024). "
    "Whereas these studies refine how technology topics are derived or forecast from patents, this manuscript tests "
    "how a second source changes the judgement drawn from a given patent taxonomy, and which parts of that change "
    "survive validation.",
    "Related manuscript. A separate manuscript that uses the same patent corpus, “Two Technological Regime "
    "Profiles in One Industry: Patent Topics, Applicant Structure and Family-Level Evidence from Electronic "
    "Ceramics”, is currently under review at Scientometrics. That manuscript studies applicant structure and "
    "technological regimes from patents alone, using a different topic model (non-negative matrix factorisation). It "
    "does not use publication data, and it reports none of the lead–lag, cross-source mapping, validation, "
    "benchmark or source-combination results presented here; the two manuscripts share no figures or tables. I would be glad to provide a copy if it "
    "would assist the editorial assessment.",
    "This manuscript has not been published previously and is not under consideration for publication elsewhere. "
    "I am the sole author and approve its submission. The research received no specific funding, and I have no "
    "competing interests to declare. The use of a generative AI tool in preparing the study is declared in the "
    "manuscript. Patent identifiers with topic assignments, the publication assignments, the validation sample, "
    "topic-level results and the analysis code are provided as supplementary material.",
    "Thank you for considering this submission.",
    "Yours sincerely,",
    "Yuming Yang\nIQRA Business School, Universiti Geomatika Malaysia, Kuala Lumpur, Malaysia\n"
    "Postal address: Aster Residence, Jalan Cheras Hartamas, Taman Cheras Hartamas, 56100 Kuala Lumpur, Malaysia\n"
    "Tel.: +60 16-439 7024\nE-mail: yangyuming541@gmail.com\nORCID: https://orcid.org/0009-0007-0279-7681",
]

d = docx.Document()
s = d.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
st = d.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(11.5)
st.paragraph_format.space_after = Pt(8)
st.paragraph_format.line_spacing = 1.15
for t in PARAS:
    p = d.add_paragraph()
    lines = t.split("\n")
    for k, line in enumerate(lines):
        r = p.add_run(line)
        if k < len(lines) - 1:
            r.add_break()
d.save(HERE / "WPI_cover_letter.docx")
print("saved; words:", sum(len(t.split()) for t in PARAS))
