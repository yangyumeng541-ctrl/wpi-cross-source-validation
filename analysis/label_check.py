"""Compact profile of every topic (main specification, T7 merged into T3) for label checking."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_pipeline as dp

rq1 = dp.HERE / "rq1_local" / "out"
corpus = pd.read_csv(dp.DEFAULTS["patent_corpus"], encoding="utf-8-sig")
t = pd.read_csv(rq1 / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")["bertopic_topic"].replace({7: 3})
raw = pd.read_pickle(dp.HERE / "cache" / "incopat_subset.pkl")
df = corpus.assign(topic=t.values).merge(raw, left_on="publication_number", right_on="公开（公告）号", how="left")
df["title"] = df.document.map(dp.split_title)
terms = pd.read_csv(rq1 / "BERTopic_Topic_Terms.csv", encoding="utf-8-sig")
rows = []
for k in sorted(x for x in df.topic.unique() if x != -1):
    d = df[df.topic == k]
    tt = ", ".join(terms[terms.topic_id == k].sort_values("rank").term.head(10))
    ipc = d.primary_ipc.str.split("/").str[0].value_counts(normalize=True).head(3).round(2).to_dict()
    app = d["申请人"].value_counts().head(3).index.tolist()
    ex = d.sample(min(6, len(d)), random_state=3).title.str[:90].tolist()
    print(f"\n=== T{k}  n={len(d)}\nterms: {tt}\nIPC: {ipc}\napplicants: {app}")
    for e in ex:
        print("  -", e)
