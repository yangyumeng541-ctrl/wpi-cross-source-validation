"""T6 check: does the science-push timing survive when T6 publications are restricted to those
whose title/abstract name its core subject (energy storage, relaxor, electrocaloric, antiferroelectric)?"""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = __import__("pathlib").Path(__file__).resolve().parent
a = pd.read_csv(HERE / "outputs" / "main" / "paper_topic_assignments.csv", encoding="utf-8-sig")
raw = pd.read_csv(HERE.parent / "openalex_data" / "openalex_papers_2005_2023.csv", usecols=["openalex_id", "abstract"])
a = a.merge(raw, on="openalex_id", how="left")
txt = (a.title.fillna("") + " " + a.abstract.fillna("")).str.lower()
core = txt.str.contains(r"energy[- ]storage|energy density|relaxor|electrocaloric|antiferroelectric|breakdown strength|recoverable")
pat = pd.read_csv(HERE / "rq1_local" / "out" / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")
corpus = pd.read_csv(HERE / "rq1_local" / "in" / "EC_BERTopic_Input_21499.csv",
                     encoding="utf-8-sig", usecols=["application_year"])
pat["year"] = corpus.application_year.values
pat["topic"] = pat.bertopic_topic.replace({7: 3})
base = np.median(a.loc[a.topic != -1, "year"]) - np.median(pat.loc[pat.topic != -1, "year"])
rng = np.random.default_rng(20261107)
core21 = txt.str.contains(r"strontium|srtio|\bbst\b|ba[0-9.]*sr|\(ba,\s*sr\)")
for t, cm in ((6, core), (21, core21)):
  yp = pat.loc[pat.topic == t, "year"].values
  for name, mask in [(f"all T{t}", a.topic == t), (f"core-subject T{t}", (a.topic == t) & cm),
                     (f"other T{t}", (a.topic == t) & ~cm)]:
    ya = a.loc[mask, "year"].values
    d = np.median(ya) - np.median(yp) - base
    b = [np.median(rng.choice(ya, len(ya))) - np.median(rng.choice(yp, len(yp))) - base for _ in range(1000)]
    print(f"{name}: n={len(ya)}, median diff={d:+.1f}, 95% CI [{np.percentile(b, 2.5):+.1f}, {np.percentile(b, 97.5):+.1f}]")
