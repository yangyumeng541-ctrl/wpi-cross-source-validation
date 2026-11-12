"""Applicant concentration per topic and nearest-topic similarity (label-check aid)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_pipeline as dp

rq1 = dp.HERE / "rq1_local" / "out"
corpus = pd.read_csv(dp.DEFAULTS["patent_corpus"], encoding="utf-8-sig")
topics = pd.read_csv(rq1 / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")["bertopic_topic"].values
raw = pd.read_pickle(dp.HERE / "cache" / "incopat_subset.pkl")
df = corpus.assign(topic=topics).merge(raw, left_on="publication_number", right_on="公开（公告）号", how="left")
emb = np.load(rq1 / "Patent_Embeddings_384d.npy")
ids, C = dp.centroids(emb, topics)
S = C @ C.T
np.fill_diagonal(S, -1)
terms = pd.read_csv(rq1 / "BERTopic_Topic_Summary.csv", encoding="utf-8-sig").set_index("topic_id")["top6_terms"]
rows = []
for i, t in enumerate(ids):
    d = df[df.topic == t]
    vc = d["申请人"].value_counts()
    yr = d.application_year.value_counts()
    peak3 = yr.sort_index().rolling(3).sum().max() / len(d)   # share filed in the busiest 3-year window
    j = S[i].argmax()
    rows.append({"topic": t, "n": len(d), "top_applicant": vc.index[0], "top_share": vc.iloc[0] / len(d),
                 "hhi_applicant": ((vc / len(d)) ** 2).sum(), "peak3yr_share": peak3,
                 "nearest_topic": ids[j], "nearest_sim": S[i, j],
                 "terms": "/".join(str(terms.get(t, "")).split(" / ")[:3])})
out = pd.DataFrame(rows).sort_values("top_share", ascending=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
out.to_csv(dp.HERE / "outputs" / "main" / "topic_applicant_concentration.csv", index=False, encoding="utf-8-sig")
