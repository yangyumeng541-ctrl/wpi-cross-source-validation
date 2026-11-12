"""Assemble the Supplementary Materials for the Systems submission into supplementary/."""
import shutil
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "supplementary"
OUT.mkdir(exist_ok=True)
REV = HERE / "outputs" / "revision"
MAIN = HERE / "outputs" / "main"

# Table S1: validation sample with the final coding (author label where given)
v = pd.read_excel(REV / "projection_validation.xlsx", sheet_name="sample")
lab = v["author_label (C/P/W)"].astype(str).str.strip()
final = lab.where(lab.isin(["C", "P", "W"]), v["claude_prelabel"])
n_author = int(lab.isin(["C", "P", "W"]).sum())
s1 = v[["no", "openalex_id", "year", "assigned_topic", "similarity", "title", "abstract_first_400"]].assign(
    ai_precode=v["claude_prelabel"], code=final, better_topic=v["better_topic"].fillna(""),
    note=v["author_note"].fillna(""))
with pd.ExcelWriter(OUT / "Table_S1_projection_validation.xlsx") as xw:
    pd.DataFrame({"Table S1": [
        "Stratified random sample of 220 matched publications (allocation proportional to topic size, "
        "at least three per topic, seed 20261109).",
        "code: C = correct (main subject matches the assigned patent topic); P = adjacent (right material "
        "family, but another patent topic fits better; better_topic gives it); W = wrong.",
        "Coding is based on title and abstract.",
        "ai_precode: pre-code from the generative AI tool (Section 3.8); code: final code after the author's "
        "check of every row; note: rows the author changed."]}).to_excel(xw, sheet_name="README", index=False)
    s1.to_excel(xw, sheet_name="sample", index=False)
print(f"Table S1: {n_author} of {len(v)} codes reviewed by the author")

# Table S2: topic-level results for all specifications
with pd.ExcelWriter(OUT / "Table_S2_topic_results.xlsx") as xw:
    src = pd.ExcelFile(MAIN / "dual_source_results.xlsx")
    for sh in src.sheet_names:
        src.parse(sh).to_excel(xw, sheet_name=sh[:31], index=False)
    for name, sheet in [("citation_and_rule_sensitivity", "Sens_citation_rule_sets"),
                        ("core_topic_ranks", "Sens_citation_rule_ranks"),
                        ("round2_sets", "Assign_correction_sets"), ("round2_ranks", "Assign_correction_ranks"),
                        ("round2_types", "Assign_correction_timing"),
                        ("round2_T6_paper_indicators", "T6_paper_indicators"),
                        ("validation_accuracy", "Validation_accuracy"),
                        ("unmatched_by_nearest_topic", "Unmatched_by_topic"),
                        ("unmatched_overrepresented_words", "Unmatched_words"),
                        ("patent_citation_coverage_by_year", "Patent_citation_coverage")]:
        pd.read_csv(REV / f"{name}.csv", encoding="utf-8-sig").to_excel(xw, sheet_name=sheet, index=False)

# Table S3: assignments (identifiers only for patents; no licensed text)
pap = pd.read_csv(MAIN / "paper_topic_assignments.csv", encoding="utf-8-sig")
corpus = pd.read_csv(HERE / "rq1_local" / "in" / "EC_BERTopic_Input_21499.csv",
                     encoding="utf-8-sig", usecols=["publication_number", "application_year"])
assign = pd.read_csv(HERE / "rq1_local" / "out" / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")
pat = corpus.assign(topic_23=assign["bertopic_topic"].values, topic_main22=assign["bertopic_topic"].replace({7: 3}).values)
with pd.ExcelWriter(OUT / "Table_S3_assignments.xlsx") as xw:
    pd.DataFrame({"note": ["topic = -1: unmatched (publications) or outlier (patents)",
                           "Publication similarity = cosine similarity to the nearest patent-topic centroid",
                           "Main specification: topic 7 merged into topic 3"]}).to_excel(xw, sheet_name="README", index=False)
    pap.to_excel(xw, sheet_name="publications", index=False)
    pat.to_excel(xw, sheet_name="patents", index=False)

# Code S1
scripts = ["ds_pipeline.py", "revision_checks.py", "revision_checks2.py", "t6_core_check.py",
           "validation_prelabel.py", "check_s3_consistency.py", "make_figures.py", "precompute_embeddings.py",
           "topic_concentration.py", "label_check.py"]
readme = """Code S1 - analysis scripts

Order of use
1. rq1/EC_BERTopic_Full_Run.py   BERTopic on the patent corpus (seed 42); writes topic labels, assignments, metadata
2. ds_pipeline.py                projection of publications, indicators, ablation arms, lead-lag, robustness
3. revision_checks.py            citation-treatment and paper-floor sensitivity; validation sample; unmatched profile
4. revision_checks2.py           assignment corrections (T6 core-subject, similarity-margin filter); validation accuracy
                                 (python revision_checks2.py --rq1-dir <run output> --validation Table_S1_projection_validation.xlsx)
5. t6_core_check.py              timing of T6 and T21 with core-subject publications
6. make_figures.py               Figures 1-2 (600 dpi)
7. check_s3_consistency.py       verifies that Table S3 reproduces the BERTopic run labels
                                 (python check_s3_consistency.py Table_S3_assignments.xlsx rq1/run_record)

rq1/run_record/ holds the record of the BERTopic run used in the paper (executed 7 November 2026):
  BERTopic_Run_Metadata.json      settings, package versions, run_completed flag, topic and outlier counts
  BERTopic_Topic_Labels.npy       topic label of each of the 21,499 patents (row order of the corpus)
  BERTopic_Patent_Assignments_ids.csv  excel_row, publication_number, bertopic_topic
  BERTopic_Topic_Summary.csv / BERTopic_Topic_Terms.csv   topic sizes and c-TF-IDF terms

Inputs are located relative to the script folder by default and can be redirected with the environment
variables EC_PATENT_CORPUS, EC_INCOPAT_EXPORT and EC_OPENALEX_PAPERS or the matching command-line options.
The patent corpus (IncoPat export) is licensed and not included; publication data come from OpenAlex.
Software: Python 3.12, BERTopic 0.17.4, sentence-transformers 6.2.0, umap-learn 0.5.12, hdbscan 0.8.44.
"""
RUN = HERE / "rq1_local" / "out"
ids = pd.read_csv(RUN / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig",
                  usecols=["excel_row", "publication_number", "bertopic_topic"])
with zipfile.ZipFile(OUT / "Code_S1_analysis_scripts.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for s in scripts:
        if (HERE / s).exists():
            z.write(HERE / s, s)
    z.write(HERE / "rq1_local" / "in" / "EC_BERTopic_Full_Run.py", "rq1/EC_BERTopic_Full_Run.py")
    for f in ["BERTopic_Run_Metadata.json", "BERTopic_Topic_Labels.npy", "BERTopic_Topic_Summary.csv",
              "BERTopic_Topic_Terms.csv"]:
        z.write(RUN / f, f"rq1/run_record/{f}")
    z.writestr("rq1/run_record/BERTopic_Patent_Assignments_ids.csv", ids.to_csv(index=False))
    z.writestr("README.txt", readme)
print(sorted(p.name for p in OUT.iterdir()))
