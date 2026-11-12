"""Supplementary materials for the WPI version: Tables S1-S3 and Code S1 from the earlier package,
plus Table S4 (mapping benchmark and family-level results from wpi_checks.py) and the new script.

Table S3 gains two columns on the patents sheet so that the family-level analysis can be rerun from the
supplementary files alone: family_group (an anonymised integer shared by records of the same IncoPat simple
family; records without a family identifier form their own group) and family_representative (True for the
record kept in family-level counts: the earliest application of each family, ties broken by corpus order).

Usage: python make_supplement_wpi.py <dual_source_emergence folder> <patent table with simple_family_id>
"""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = Path(sys.argv[1])
SRC = PROJ / "Systems_supplementary_materials.zip"
WPI = PROJ / "outputs" / "wpi"
src = zipfile.ZipFile(SRC)

# Table S3 with family grouping
s3 = pd.read_excel(io.BytesIO(src.read("Table_S3_assignments.xlsx")), sheet_name=None)
pat = s3["patents"]
fam = pd.read_csv(sys.argv[2], encoding="utf-8-sig", low_memory=False,
                  usecols=["excel_row", "publication_number", "application_date", "simple_family_id"])
corpus_order = pd.read_csv(PROJ / "rq1_local" / "in" / "EC_BERTopic_Input_21499.csv", encoding="utf-8-sig",
                           usecols=["excel_row", "publication_number"])
assert (corpus_order["publication_number"].values == pat["publication_number"].values).all()
f = corpus_order.merge(fam, on=["excel_row", "publication_number"], how="left")
assert len(f) == len(pat)
key = f["simple_family_id"].astype("string").fillna("row_" + f["excel_row"].astype(str))
f["family_group"] = pd.factorize(key)[0] + 1
rep = f.sort_values(["application_date", "excel_row"], kind="mergesort").drop_duplicates("family_group").index
f["family_representative"] = f.index.isin(rep)
pat["family_group"] = f["family_group"].values
pat["family_representative"] = f["family_representative"].values
s3["patents"] = pat
s3["README"] = pd.concat([s3["README"], pd.DataFrame({"note": [
    "family_group: anonymised integer shared by patent records of the same IncoPat simple family "
    "(records without a family identifier form their own group)",
    "family_representative: True for the record kept in family-level counts (earliest application of each "
    "family; ties broken by corpus order)"]})], ignore_index=True)
S3_PATH = HERE / "Table_S3_assignments.xlsx"
with pd.ExcelWriter(S3_PATH) as xw:
    for sh in ("README", "publications", "patents"):
        s3[sh].to_excel(xw, sheet_name=sh, index=False)
print("S3 families:", int(pat["family_representative"].sum()),
      "| topic-assigned families:", int((pat["family_representative"] & (pat["topic_main22"] != -1)).sum()))

# Table S4
s4 = io.BytesIO()
with pd.ExcelWriter(s4) as xw:
    pd.DataFrame({"Table S4": [
        "Cross-source mapping benchmark and family-level counting (main specification, 22 topics).",
        "mapping_benchmark: 218 coded publications with a reference topic (assigned topic if coded C; the named better "
        "topic if coded P or W; unmatched if no patent topic fits). precision_retained = share of retained sample "
        "publications assigned to their reference topic; main_precision_same_rows = precision of the main embedding "
        "mapping on the same retained publications; coverage_all_publications = share of all 19,683 publications matched.",
        "mapping_dual_ranks: dual-source ranks and Jenks set under the embedding and TF-IDF mappings.",
        "family_level_ranks: patent-only and dual-source ranks with records and with IncoPat simple families under two "
        "rules: (a) the earliest record of each family in the full corpus is kept and decides the family's topic "
        "(families whose earliest record is an outlier drop out); (b) families are deduplicated within each topic, "
        "so a family counts once in every topic where it has a record. Topic-assigned records span 11,212 families; "
        "rule (a) keeps 11,147, rule (b) gives 11,315 topic-family pairs. T19: 132 records, 57 families, 47 with "
        "their earliest record in T19.",
        "family_level_leadlag: lead-lag class and median difference (years) with records and under both family rules.",
        "Reproducibility: Table S3 (family_group, family_representative) reproduces the family grouping and, with the "
        "publication assignments, the family-level lead-lag; recomputing indicators and mappings needs the licensed "
        "patent records and the publication texts (see Data availability).",
        "Produced by wpi_checks.py (Code S1)."]}).to_excel(xw, sheet_name="README", index=False)
    for name in ("mapping_benchmark", "mapping_dual_ranks", "family_level_ranks", "family_level_leadlag"):
        pd.read_csv(WPI / f"{name}.csv", encoding="utf-8-sig").to_excel(xw, sheet_name=name, index=False)

with zipfile.ZipFile(HERE / "WPI_supplementary_materials.zip", "w", zipfile.ZIP_DEFLATED) as out:
    for n in src.namelist():
        b = src.read(n)
        if n == "Table_S3_assignments.xlsx":
            b = S3_PATH.read_bytes()
        if n == "Code_S1_analysis_scripts.zip":
            zi = zipfile.ZipFile(io.BytesIO(b)); buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zo:
                for m in zi.namelist():
                    c = zi.read(m)
                    if m == "make_figures.py":
                        c = c.replace(b"Publication figures for the Systems submission", b"Publication figures for the manuscript")
                    if m == "README.txt":
                        c = c.replace(b"6. make_figures.py",
                                      b"6. wpi_checks.py               mapping benchmark (TF-IDF baseline, thresholds) and family-level counting\n"
                                      b"                                 (python wpi_checks.py --rq1-dir <run output> --families Table_S3_assignments.xlsx)\n"
                                      b"7. make_figure1_wpi.py         Figure 1 (research framework, 600 dpi PNG/TIFF and vector PDF)\n"
                                      b"   make_figures.py").replace(b"Figures 1-2 (600 dpi)",
                                      b"Figure 2 (600 dpi); its Figure 1 routine draws an earlier framework and is superseded by make_figure1_wpi.py") \
                                      .replace(b"7. check_s3_consistency.py", b"8. check_s3_consistency.py")
                    zo.writestr(m, c)
                zo.write(PROJ / "wpi_checks.py", "wpi_checks.py")
                zo.write(HERE / "make_figure1_wpi.py", "make_figure1_wpi.py")
            b = buf.getvalue()
        out.writestr(n, b)
    out.writestr("Table_S4_mapping_benchmark_and_family_counts.xlsx", s4.getvalue())
z = zipfile.ZipFile(HERE / "WPI_supplementary_materials.zip")
print(z.namelist())
print(zipfile.ZipFile(io.BytesIO(z.read("Code_S1_analysis_scripts.zip"))).read("README.txt").decode()[:1400])
