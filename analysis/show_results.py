"""Print the key tables of a pipeline run (for checking)."""
import sys
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 60)
run = Path(sys.argv[1])
rq1 = Path(sys.argv[2])
x = pd.read_excel(run / "dual_source_results.xlsx", sheet_name=None)
terms = pd.read_csv(rq1 / "BERTopic_Topic_Summary.csv", encoding="utf-8-sig").set_index("topic_id")["top6_terms"]
terms = terms.fillna("").str.split(" / ").str[:3].str.join("/")
ll = x["RQ2_lead_lag"]; ll["terms"] = ll.topic.map(terms)
print("baseline diff:", ll["baseline_diff"].iloc[0])
print(ll[["topic", "terms", "n_patents", "n_papers", "paper_patent_ratio", "median_diff", "median_diff_lo", "median_diff_hi",
          "cum50_diff", "xcorr_best_lag", "xcorr_r", "type", "patent_cn_share", "patent_academic_share",
          "paper_cn_share"]].round(2).to_string(index=False))
for arm in [k[4:] for k in x if k.startswith("RQ3_") and k[4:] not in ("comparison", "entropy_weights", "emerging_frequency")]:
    r = x[f"RQ3_{arm}"]; r["terms"] = r.topic.map(terms)
    print("\n==", arm)
    print(r[["rank", "topic", "terms", "n_docs", "growth_z", "novelty_z", "continuity_z", "impact_z",
             "score", "emerging"]].round(3).to_string(index=False))
print("\n== weights\n", x["RQ3_entropy_weights"].round(3).to_string())
print("\n== robustness\n", x["Robustness"].drop(columns=["label"]).to_string(index=False))
print("\n== RQ2 type stability\n", x["RQ2_type_stability"].to_string())
print("\n== RQ3 emerging frequency (of 8 specifications)\n", x["RQ3_emerging_frequency"].to_string())
