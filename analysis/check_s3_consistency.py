"""Verify that Supplementary Table S3 reproduces the topic assignments of the BERTopic run.

Usage: python check_s3_consistency.py <Table_S3_assignments.xlsx> <run_record folder>
The run_record folder holds BERTopic_Topic_Labels.npy, BERTopic_Patent_Assignments_21499.csv
and BERTopic_Run_Metadata.json written by EC_BERTopic_Full_Run.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

s3, rec = Path(sys.argv[1]), Path(sys.argv[2])
pat = pd.read_excel(s3, sheet_name="patents")
labels = np.load(rec / "BERTopic_Topic_Labels.npy")
f = rec / "BERTopic_Patent_Assignments_21499.csv"
assign = pd.read_csv(f if f.exists() else rec / "BERTopic_Patent_Assignments_ids.csv", encoding="utf-8-sig")
meta = json.loads((rec / "BERTopic_Run_Metadata.json").read_text(encoding="utf-8"))

assert len(pat) == len(labels) == len(assign) == 21499
assert (pat["publication_number"].values == assign["publication_number"].values).all()
assert (pat["topic_23"].values == labels).all(), "S3 topic_23 differs from the run labels"
assert (assign["bertopic_topic"].values == labels).all()
assert (pat["topic_main22"].values == np.where(labels == 7, 3, labels)).all()
n_topics = len(set(labels.tolist()) - {-1})
assert meta["run_completed"] and meta["comparison"]["n_topics_excluding_minus_1"] == n_topics == 23
assert meta["comparison"]["outlier_n"] == int((labels == -1).sum())
print(f"OK: 21,499 patents; S3 matches the run labels row by row; {n_topics} topics; "
      f"{int((labels == -1).sum())} outliers; run_completed={meta['run_completed']}")
