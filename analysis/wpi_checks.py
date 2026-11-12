"""Checks added for the World Patent Information version (main partition, 22 topics).

  M  cross-source mapping benchmark on the 220-publication validation sample (Table S1):
     sentence-embedding centroids (main, P5) vs. thresholds P0/P1/P10, margin filters P25/P50,
     and a TF-IDF centroid baseline with the same topic-specific P5 rule and without a threshold.
     Each sampled publication has a reference topic: the assigned topic when coded C, the better
     topic named by the coder when coded P (or W with a named topic), and "unmatched" when coded W
     with no fitting topic. Coverage on the full publication set is reported alongside.
     The dual-source ranks are also recomputed with the TF-IDF mapping.
  F  family-level counting: patents deduplicated by IncoPat simple family (earliest application
     kept), patent-only and dual-source arms and lead-lag recomputed.

Usage: python wpi_checks.py --rq1-dir rq1_local/out --families <analysis_dataset_enriched.csv>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import ds_pipeline as dp
import revision_checks as rc

SHOW = [3, 6, 8, 11, 12, 19]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def topic_id(s):
    s = str(s)
    return int(s.split()[0][1:]) if s.startswith("T") and s.split()[0][1:].isdigit() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-dir", required=True)
    ap.add_argument("--families", required=True)
    ap.add_argument("--validation", default=str(dp.HERE / "supplementary" / "Table_S1_projection_validation.xlsx"))
    ap.add_argument("--out", default=str(dp.HERE / "outputs" / "wpi"))
    for k, v in dp.DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = dp.HERE / "cache"

    pat = dp.load_patents(args, cache)
    pat["cites_raw"] = pat["被引证次数"].astype(float)
    pat["topic"] = pat["topic"].replace({7: 3})
    pap = dp.load_papers(args.papers)
    pap["cites_raw"] = pap["cites"]
    pat_emb = np.load(Path(args.rq1_dir) / "Patent_Embeddings_384d.npy")
    pap_emb = dp.embed(pap["document"], cache / "paper_doc_emb.npy")
    topics = pat["topic"].values
    ids = sorted(t for t in set(topics) if t != -1)

    # ------------------------------------------------------------ mappings on the full set
    maps = {}
    for pct in (None, 1, 5, 10):
        maps[f"Embedding, P{pct or 0} threshold"] = dp.project(pat_emb, topics, pap_emb, pct)[0]
    _, C = dp.centroids(pat_emb, topics)
    S = np.sort(pap_emb @ C.T, axis=1)
    margin = S[:, -1] - S[:, -2]
    main = maps["Embedding, P5 threshold"]
    q25, q50 = np.percentile(margin[main != -1], [25, 50])
    maps["Embedding, P5 + margin filter P25"] = np.where(margin < q25, -1, main)
    maps["Embedding, P5 + margin filter P50"] = np.where(margin < q50, -1, main)

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.5,
                          sublinear_tf=True, dtype=np.float32)
    Xp = vec.fit_transform(pat["document"])
    Xa = vec.transform(pap["document"])
    Ct = np.vstack([np.asarray(Xp[topics == t].mean(0)).ravel() for t in ids])
    Ct /= np.linalg.norm(Ct, axis=1, keepdims=True)
    own = np.full(len(topics), np.nan)
    for i, t in enumerate(ids):
        own[topics == t] = np.asarray(Xp[topics == t] @ Ct[i]).ravel()
    St = np.asarray(Xa @ Ct.T)
    best = St.argmax(1)
    sim_t = St[np.arange(len(St)), best]
    top_t = np.array([ids[b] for b in best])
    thr_t = {t: np.nanpercentile(own[topics == t], 5) for t in ids}
    maps["TF-IDF, P5 threshold"] = np.where(sim_t >= np.array([thr_t[t] for t in top_t]), top_t, -1)
    maps["TF-IDF, no threshold"] = top_t

    # ------------------------------------------------------------ validation sample
    val = pd.read_excel(args.validation, sheet_name="sample")
    pos = pd.Series(np.arange(len(pap)), index=pap["openalex_id"])
    val["row"] = val["openalex_id"].map(pos)
    assert val["row"].notna().all(), "validation ids not found"
    val["row"] = val["row"].astype(int)
    val["assigned"] = val["assigned_topic"].map(topic_id)
    assert (val["assigned"].values == main[val["row"].values]).all(), "sample does not match main mapping"
    bt = val["better_topic"].map(topic_id)
    val["ref"] = np.where(val["code"] == "C", val["assigned"], bt.fillna(-1)).astype(int)   # -1 = should stay unmatched
    # two rows coded P name the assigned topic itself as the better topic: no usable reference
    val = val[~((val["code"] != "C") & (val["ref"] == val["assigned"]))].reset_index(drop=True)
    print("benchmark sample:", len(val), val["code"].value_counts().to_dict())

    rows = []
    for name, m in maps.items():
        got = m[val["row"].values]
        kept = got != -1
        correct = got == val["ref"].values
        n_keep, n_ok_keep = int(kept.sum()), int((correct & kept).sum())
        lo, hi = wilson(n_ok_keep, n_keep)
        pw = val["code"].isin(["P", "W"]).values
        rows.append({
            "method": name,
            "coverage_all_publications": round(float((m != -1).mean()), 3),
            "sample_retained": n_keep,
            "precision_retained": round(n_ok_keep / n_keep, 3) if n_keep else np.nan,
            "precision_ci": f"{lo:.2f}-{hi:.2f}",
            "correct_of_sample": int(correct.sum()),
            "share_correct_of_sample": round(float(correct.mean()), 3),
            "fixed_among_main_errors": int((correct & pw).sum()),
            "agree_with_main": round(float((got == main[val["row"].values]).mean()), 3),
            # precision of the main mapping on the same retained rows (same-row comparison)
            "main_precision_same_rows": round(float((main[val["row"].values] == val["ref"].values)[kept].mean()), 3)
            if n_keep else np.nan,
        })
    bench = pd.DataFrame(rows)
    bench.to_csv(out / "mapping_benchmark.csv", index=False, encoding="utf-8-sig")

    # dual-source ranks with alternative mappings
    rank_rows = []
    for name in ("Embedding, P5 threshold", "TF-IDF, P5 threshold", "TF-IDF, no threshold"):
        q = pap.copy(); q["topic"] = maps[name]
        sets = rc.arms(pat, q, ids)
        rank_rows.append({"mapping": name, "matched_share": round(float((q.topic != -1).mean()), 3),
                          "dual_set": " ".join(f"T{t}" for t in sets["patent_paper"]),
                          **{f"T{t}": int(rc.RANKS["patent_paper"].get(t, -1)) for t in SHOW}})
    mrank = pd.DataFrame(rank_rows)
    mrank.to_csv(out / "mapping_dual_ranks.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ family-level counting
    if str(args.families).endswith(".xlsx"):
        # Supplementary Table S3: family_group (anonymised) and family_representative per patent record
        s3 = pd.read_excel(args.families, sheet_name="patents")
        assert (s3["publication_number"].values == pat["publication_number"].values).all()
        pf = pat[s3["family_representative"].astype(bool).values].copy()
        fam_id = s3["family_group"].values
        order = ["year", "excel_row"]                       # S3 has no full application date
    else:
        fam = pd.read_csv(args.families, encoding="utf-8-sig", low_memory=False,
                          usecols=["excel_row", "publication_number", "application_date", "simple_family_id"])
        pf = pat.merge(fam, on=["excel_row", "publication_number"], how="left")
        assert len(pf) == len(pat)
        pf["fam"] = pf["simple_family_id"].astype("string").fillna("row_" + pf["excel_row"].astype(str))
        fam_id = pf["fam"].values
        pat = pat.assign(application_date=pf["application_date"].values)
        order = ["application_date", "excel_row"]
        pf = pf.sort_values(["application_date", "excel_row"], kind="mergesort").drop_duplicates("fam").sort_index()
    # alternative rule: deduplicate families within each topic, so a family counts once in every topic
    # in which it has a topic-assigned record (no single representative decides the family's topic)
    pw = (pat.assign(fam=fam_id)[pat["topic"] != -1]
          .sort_values(order, kind="mergesort").drop_duplicates(["fam", "topic"]).sort_index())
    t19 = pat.assign(fam=fam_id)
    t19_fams = t19.loc[t19.topic == 19, "fam"].unique()
    print("T19 records:", int((t19.topic == 19).sum()), "| families touched by T19 records:", len(t19_fams),
          "| families whose representative is in T19:", int((pf.topic == 19).sum()),
          "| topic-assigned records span", int(t19.loc[t19.topic != -1, "fam"].nunique()), "families")
    q = pap.copy(); q["topic"] = main
    fam_rows = []
    for label, P in (("records", pat), ("families (earliest record decides topic)", pf),
                     ("families (deduplicated within topic)", pw)):
        sets = rc.arms(P, q, ids)
        cnt = P[P.topic != -1].groupby("topic").size()
        fam_rows.append({"count": label, "patents": int((P.topic != -1).sum()),
                         "patent_only_set": " ".join(f"T{t}" for t in sets["patent_only"]),
                         "dual_set": " ".join(f"T{t}" for t in sets["patent_paper"]),
                         **{f"T{t}_po": int(rc.RANKS["patent_only"].get(t, -1)) for t in SHOW},
                         **{f"T{t}_dual": int(rc.RANKS["patent_paper"].get(t, -1)) for t in SHOW},
                         "T0_n": int(cnt.get(0, 0)), "T1_n": int(cnt.get(1, 0)), "T19_n": int(cnt.get(19, 0)),
                         "T12_n": int(cnt.get(12, 0)), "T6_n": int(cnt.get(6, 0))})
    famtab = pd.DataFrame(fam_rows)
    famtab.to_csv(out / "family_level_ranks.csv", index=False, encoding="utf-8-sig")
    ll_r = dp.lead_lag(pat, q, ids).set_index("topic")
    ll_f = dp.lead_lag(pf, q, ids).set_index("topic")
    ll_w = dp.lead_lag(pw, q, ids).set_index("topic")
    def fmt(ll, t):
        d = ll.loc[t, "median_diff"]
        if pd.isna(d):   # patent-dominated topics: too few matched publications for a timing estimate
            return f"{ll.loc[t, 'type']} (timing not estimated: too few matched publications)"
        return f"{ll.loc[t, 'type']} ({d:+.0f})"

    lead = pd.DataFrame({"records": [fmt(ll_r, t) for t in ll_r.index],
                         "families": [fmt(ll_f, t) for t in ll_r.index],
                         "families_within_topic": [fmt(ll_w, t) for t in ll_r.index]},
                        index=[f"T{t}" for t in ll_r.index])
    lead.to_csv(out / "family_level_leadlag.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(bench.to_string()); print(mrank.to_string()); print(famtab.to_string())
    print(lead[(lead.records.str.contains("science|industry|co-ev")) | (lead.families.str.contains("science|industry|co-ev"))])
    (out / "summary.json").write_text(json.dumps({"margin_q25": float(q25), "margin_q50": float(q50),
                                                  "tfidf_vocab": len(vec.vocabulary_)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

