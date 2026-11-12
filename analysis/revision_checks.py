"""Checks added for the revision (reviewer points 1, 3, 4).

  A  citation-missingness sensitivity: impact dropped / blank patent citations treated as
     missing / age-normalised impact, under the three topic partitions
  B  combination-rule comparison: main, available-sources, pooled, and the main rule with
     minimum-paper thresholds 10 and 50
  C  projection validation sample: 200 matched publications (stratified by topic) and an
     over-representation profile of unmatched publications

Usage: python revision_checks.py --rq1-dir ../rq1_local/out --out outputs/revision
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import ds_pipeline as dp

PARTITIONS = {"unmerged23": {}, "main22": {7: 3}, "family": {7: 3, 9: 10, 15: 10, 19: 10, 20: 10}}
COLS4 = ("growth", "novelty", "continuity", "impact")


def arms(pat, pap, ids, impact="zero", cols=COLS4, min_docs=30):
    """run_arms with switches for the impact definition, the indicator set and the paper floor."""
    allp = pd.concat([pat[["topic", "year", "cites", "cites_raw", "source"]],
                      pap[["topic", "year", "cites", "cites_raw", "source"]]], ignore_index=True)
    if impact == "zero":
        allp["imp"] = dp.scale_impact(allp)
    elif impact == "missing":                                   # blank patent field = unknown
        allp["imp"] = np.log1p(allp["cites_raw"]) / allp.groupby("source")["cites_raw"].transform(
            lambda s: np.log1p(s).max() or 1)
    elif impact == "age":                                       # percentile within source and year
        allp["imp"] = allp.groupby(["source", "year"])["cites_raw"].rank(pct=True)
    ind_p = dp.indicators(allp[allp.source == "patent"], ids)
    ind_a = dp.indicators(allp[allp.source == "paper"], ids)
    cols = list(cols)
    ok_p, ok_a = ind_p["n_docs"] >= min_docs, ind_a["n_docs"] >= min_docs

    def mm(ind, ok):
        X = ind.loc[ok, cols].astype(float)
        Z = (X - X.min()) / (X.max() - X.min()).replace(0, 1)
        out = pd.DataFrame(np.nan, index=ind.index, columns=cols)
        out.loc[ok] = Z.values
        return out

    zp, za = mm(ind_p, ok_p), mm(ind_a, ok_a)

    def combined(fill_zero):
        Z = pd.concat([zp, za.fillna(0) if fill_zero else za]).groupby(level=0).mean()
        ind = ind_p[["topic"]].copy()
        ind["n_docs"] = np.where(ok_p, ind_p["n_docs"] + ind_a["n_docs"], 0)
        ind[cols] = Z.loc[ind.index, cols].values
        return ind

    arm_ind = {"patent_only": ind_p, "patent_paper": combined(True), "patent_paper_avail": combined(False),
               "patent_paper_pooled": dp.indicators(allp, ids)}
    sets = {}
    for name, ind in arm_ind.items():
        ok = ind["n_docs"] >= min_docs
        res, _ = dp.entropy_score(ind[ok].reset_index(drop=True), cols=tuple(cols))
        sets[name] = sorted(int(t) for t in dp.emerging(res)[0])
        RANKS[name] = res.set_index("topic")["score"].rank(ascending=False, method="min").astype(int)
    return sets


RANKS = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-dir", required=True)
    ap.add_argument("--out", default=str(dp.HERE / "outputs" / "revision"))
    for k, v in dp.DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    ap.add_argument("--ranks-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = dp.HERE / "cache"

    pat0 = dp.load_patents(args, cache)
    pat0["cites_raw"] = pat0["被引证次数"].astype(float)          # NaN where the field is blank
    pap = dp.load_papers(args.papers)
    pap["cites_raw"] = pap["cites"]
    pat_emb = np.load(Path(args.rq1_dir) / "Patent_Embeddings_384d.npy")
    pap_emb = dp.embed(pap["document"], cache / "paper_doc_emb.npy")

    # ---------------- A + B
    rows, rank_rows = [], []
    for pname, mapping in PARTITIONS.items():
        pat = pat0.copy()
        if mapping:
            pat["topic"] = pat["topic"].replace(mapping)
        topics = pat["topic"].values
        ids = sorted(t for t in set(topics) if t != -1)
        q = pap.copy()
        q["topic"], q["sim"], _ = dp.project(pat_emb, topics, pap_emb, 5)
        specs = {
            "A0 baseline (blank citations = 0)": dict(),
            "A1 impact indicator dropped": dict(cols=COLS4[:3]),
            "A2 blank patent citations = missing": dict(impact="missing"),
            "A3 age-normalised impact (percentile within source-year)": dict(impact="age"),
            "B1 main rule, paper floor 10": dict(min_docs=10),
            "B2 main rule, paper floor 50": dict(min_docs=50),
        }
        for sname, kw in specs.items():
            s = arms(pat, q, ids, **kw)
            rows.append({"partition": pname, "spec": sname, **{k: " ".join(f"T{t}" for t in v) for k, v in s.items()}})
            for arm in ("patent_only", "patent_paper"):
                r = RANKS[arm]
                rank_rows.append({"partition": pname, "spec": sname, "arm": arm,
                                  **{f"T{t}": r.get(t, np.nan) for t in (3, 6, 8, 11, 12, 18, 19, 15, 0, 22)}})
        if pname == "main22":
            main_pap = q
    res = pd.DataFrame(rows)
    res.to_csv(out / "citation_and_rule_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(res.to_string())
    rk = pd.DataFrame(rank_rows)
    rk.to_csv(out / "core_topic_ranks.csv", index=False, encoding="utf-8-sig")
    print(rk.to_string())
    if getattr(args, "ranks_only", False):
        return

    # patent citation coverage by year (blank field share)
    cov = pat0.groupby("year")["cites_raw"].apply(lambda s: s.notna().mean()).round(3)
    cov.to_csv(out / "patent_citation_coverage_by_year.csv", encoding="utf-8-sig")

    # ---------------- C  validation sample
    rng = np.random.default_rng(20261109)
    m = main_pap[main_pap.topic != -1]
    share = m.topic.value_counts(normalize=True)
    n_per = (share * 200).round().astype(int).clip(lower=3)   # every topic with papers gets >= 3
    n_per = n_per[n_per.index.isin(m.topic.unique())]
    picks = []
    for t, n in n_per.items():
        pool = m[m.topic == t]
        picks.append(pool.sample(min(n, len(pool)), random_state=int(rng.integers(1e9))))
    samp = pd.concat(picks)
    samp = samp.sample(frac=1, random_state=1)
    samp[["openalex_id", "year", "topic", "sim", "title", "abstract"]].assign(
        abstract=lambda d: d["abstract"].fillna("").str[:400]).to_csv(
        out / "validation_sample_raw.csv", index=False, encoding="utf-8-sig")
    print("validation sample", len(samp), "topics", samp.topic.nunique())

    # unmatched profile: nearest topic and over-represented title words
    um = main_pap[main_pap.topic == -1].copy()
    ids, C = dp.centroids(pat_emb, pat0["topic"].replace({7: 3}).values)
    um["nearest"] = np.array(ids)[(pap_emb[um.index] @ C.T).argmax(1)]
    near = um["nearest"].value_counts().rename("unmatched").to_frame()
    near["matched"] = m.topic.value_counts()
    near.fillna(0).astype(int).to_csv(out / "unmatched_by_nearest_topic.csv", encoding="utf-8-sig")
    tok = lambda s: re.findall(r"[a-z][a-z\-]{3,}", s.lower())
    cu, cm = Counter(), Counter()
    for t in um.title: cu.update(set(tok(t)))
    for t in m.title: cm.update(set(tok(t)))
    nu, nm = len(um), len(m)
    words = pd.DataFrame([{"word": w, "unmatched_share": cu[w] / nu, "matched_share": cm[w] / nm,
                           "ratio": (cu[w] / nu) / ((cm[w] + 1) / nm)} for w in cu if cu[w] >= 80])
    words.sort_values("ratio", ascending=False).head(40).to_csv(out / "unmatched_overrepresented_words.csv",
                                                                index=False, encoding="utf-8-sig")
    print(words.sort_values("ratio", ascending=False).head(25).to_string())
    print(near.head(10))
    print(cov.to_string())


if __name__ == "__main__":
    main()
