"""Profile one patent topic for manual label checking.

Usage: python inspect_topic.py <topic_id> [n_random]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_pipeline as dp

t = int(sys.argv[1]); n_rand = int(sys.argv[2]) if len(sys.argv) > 2 else 15
rq1 = dp.HERE / "rq1_local" / "out"
corpus = pd.read_csv(dp.DEFAULTS["patent_corpus"], encoding="utf-8-sig")
assign = pd.read_csv(rq1 / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")
raw = pd.read_pickle(dp.HERE / "cache" / "incopat_subset.pkl")
full = pd.read_pickle(r"C:\Users\姜剑波\AppData\Local\Temp\claude\fafd5d838891c735\b5546d93-8173-4465-a7f2-7816fd1c6769\scratchpad\incopat_raw.pkl") \
    if Path(r"C:\Users\姜剑波\AppData\Local\Temp\claude\fafd5d838891c735\b5546d93-8173-4465-a7f2-7816fd1c6769\scratchpad\incopat_raw.pkl").exists() else None
df = corpus.assign(topic=assign["bertopic_topic"].values)
df = df.merge(raw, left_on="publication_number", right_on="公开（公告）号", how="left")
if full is not None:
    df = df.merge(full[["公开（公告）号", "标题 (中文)", "申请人类型"]].drop_duplicates("公开（公告）号"),
                  on="公开（公告）号", how="left")
d = df[df.topic == t].copy()
terms = pd.read_csv(rq1 / "BERTopic_Topic_Terms.csv", encoding="utf-8-sig")
print(f"== Topic {t}: {len(d)} patents")
print("terms:", ", ".join(terms[terms.topic_id == t].sort_values("rank").term))
print("\n-- years\n", d.application_year.value_counts().sort_index().to_string())
print("\n-- applicant country\n", d.applicant_country_export.value_counts().head(5).to_string())
print("\n-- primary IPC (subclass / group)")
print(d.primary_ipc.str[:4].value_counts().head(8).to_string())
print(d.primary_ipc.str.split("/").str[0].value_counts().head(10).to_string())
print("\n-- top applicants\n", d["申请人"].value_counts().head(15).to_string())
print("\n-- academic applicant share:", round(d["申请人"].fillna("").str.contains(dp.ACADEMIC_RE).mean(), 3))
# what is the material system? keyword hits in the English abstract
kw = {"energy storage": r"energy storage", "piezoelectric": r"piezoelectric", "dielectric": r"dielectric",
      "microwave": r"microwave", "PTC/NTC thermistor": r"thermistor|positive temperature|negative temperature",
      "varistor": r"varistor|pressure.sensitive", "capacitor": r"capacitor", "BaTiO3/barium titanate": r"batio3|barium titanate",
      "PVA binder": r"polyvinyl alcohol|pva", "ball milling": r"ball mill", "sintering": r"sinter",
      "granulation": r"granulat", "pressing/tableting": r"press|tablet"}
print("\n-- keyword share in documents")
for k, p in kw.items():
    print(f"{k:24s} {d.document.str.contains(p, case=False, regex=True).mean():.2f}")
rng = np.random.default_rng(1)
print("\n-- representative documents")
rep = pd.read_csv(rq1 / "BERTopic_Representative_Documents.csv", encoding="utf-8-sig")
for _, r in rep[rep.topic_id == t].iterrows():
    print(f"[{r.publication_number} {r.application_year} {r.primary_ipc}] {r.document_excerpt[:350]}\n")
print("\n-- random documents")
for _, r in d.sample(min(n_rand, len(d)), random_state=1).iterrows():
    cn = r.get("标题 (中文)", "")
    print(f"[{r.publication_number} {r.application_year} {r.primary_ipc} | {r['申请人']}] {cn}\n   {r.document[:420]}\n")
