"""Second-round checks (main partition, 22 topics).

  C1  T6 scored from core-subject publications only (others set unmatched)
  C2  ambiguous assignments removed: publications whose best and second-best topic
      similarities differ by less than the 25th / 50th percentile margin
  C3  C1 and C2 (median margin) together
  For each: emerging sets and ranks in all arms, and RQ2 timing types.
  Also: validation accuracy weighted by topic size, with Wilson 95% intervals.

Usage: python revision_checks2.py --rq1-dir rq1_local/out --out outputs/revision
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import ds_pipeline as dp
import revision_checks as rc

CORE6 = r"energy[- ]storage|energy density|relaxor|electrocaloric|antiferroelectric|breakdown strength|recoverable"
SHOW = [3, 6, 8, 11, 12, 18, 19, 15, 21, 2, 13]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-dir", required=True)
    ap.add_argument("--out", default=str(dp.HERE / "outputs" / "revision"))
    ap.add_argument("--validation", help="Table_S1_projection_validation.xlsx (default: working file in --out)")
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
    pap["topic"], pap["sim"], _ = dp.project(pat_emb, topics, pap_emb, 5)
    _, C = dp.centroids(pat_emb, topics)
    S = np.sort(pap_emb @ C.T, axis=1)
    pap["margin"] = S[:, -1] - S[:, -2]
    txt = (pap.title.fillna("") + " " + pap.abstract.fillna("")).str.lower()
    core6 = txt.str.contains(CORE6)
    matched = pap.topic != -1
    q25, q50 = np.percentile(pap.loc[matched, "margin"], [25, 50])

    def variant(name):
        q = pap.copy()
        if name in ("C1", "C3"):
            q.loc[(q.topic == 6) & ~core6, "topic"] = -1
        if name == "C2a":
            q.loc[q.margin < q25, "topic"] = -1
        if name in ("C2b", "C3"):
            q.loc[q.margin < q50, "topic"] = -1
        return q

    labels = {"A0": "Main specification", "C1": "T6 core-subject publications only",
              "C2a": "Ambiguous assignments removed (margin < P25)",
              "C2b": "Ambiguous assignments removed (margin < P50)", "C3": "C1 + C2b"}
    set_rows, rank_rows, type_rows, ind_rows = [], [], [], []
    for v, lab in labels.items():
        q = pap.copy() if v == "A0" else variant(v)
        sets = rc.arms(pat, q, ids)
        set_rows.append({"spec": lab, "matched_share": round((q.topic != -1).mean(), 3),
                         **{k: " ".join(f"T{t}" for t in s) for k, s in sets.items()}})
        for arm in ("patent_only", "patent_paper", "patent_paper_avail", "patent_paper_pooled"):
            r = rc.RANKS[arm]
            rank_rows.append({"spec": lab, "arm": arm, **{f"T{t}": r.get(t, np.nan) for t in SHOW}})
        ll = dp.lead_lag(pat, q, ids).set_index("topic")
        type_rows.append({"spec": lab, **{f"T{t}": f"{ll.loc[t, 'type']} ({ll.loc[t, 'median_diff']:+.0f})"
                                         if t in ll.index and ll.loc[t, "n_papers"] > 0 else "" for t in SHOW}})
        # paper-side indicators of T6
        d = q[q.topic == 6]
        ind = dp.indicators(d.assign(imp=0.0), [6]).iloc[0]
        ind_rows.append({"spec": lab, "T6_papers": int(ind.n_docs), "growth": round(ind.growth, 3),
                         "novelty": round(ind.novelty, 1), "continuity": round(ind.continuity, 3)})
    pd.DataFrame(set_rows).to_csv(out / "round2_sets.csv", index=False, encoding="utf-8-sig")
    rk = pd.DataFrame(rank_rows); rk.to_csv(out / "round2_ranks.csv", index=False, encoding="utf-8-sig")
    ty = pd.DataFrame(type_rows); ty.to_csv(out / "round2_types.csv", index=False, encoding="utf-8-sig")
    t6 = pd.DataFrame(ind_rows); t6.to_csv(out / "round2_T6_paper_indicators.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print("margin P25/P50:", round(q25, 4), round(q50, 4))
    print(pd.DataFrame(set_rows).to_string()); print(rk.to_string()); print(ty.to_string()); print(t6.to_string())

    # validation accuracy, weighted by the number of matched publications per topic
    # accepts Supplementary Table S1 (columns ai_precode, code) or the working file
    # (columns claude_prelabel, author_label (C/P/W))
    vpath = Path(args.validation) if args.validation else out / "projection_validation.xlsx"
    val = pd.read_excel(vpath, sheet_name="sample")
    if "code" in val.columns:
        val["code"] = val["code"].astype(str).str.strip()
        n_final = int(val["code"].isin(["C", "P", "W"]).sum())
    else:
        lab = val["author_label (C/P/W)"].astype(str).str.strip()
        val["code"] = lab.where(lab.isin(["C", "P", "W"]), val["claude_prelabel"]).str.strip()
        n_final = int(lab.isin(["C", "P", "W"]).sum())
    val["topic"] = val["assigned_topic"].str.extract(r"T(\d+)").astype(int)
    size = pap.loc[matched, "topic"].value_counts()
    g = val.groupby("topic")["code"].agg(n="size", C=lambda x: (x == "C").sum(), P=lambda x: (x == "P").sum())
    g["w"] = size.reindex(g.index).fillna(0) / size.sum()
    rows = []
    for name, mask in [("all", slice(None))] + [(f"T{t}", t) for t in g.index]:
        sub = g if name == "all" else g.loc[[mask]]
        n, c, cp = sub.n.sum(), sub.C.sum(), (sub.C + sub.P).sum()
        lo, hi = wilson(c, n); lo2, hi2 = wilson(cp, n)
        rows.append({"group": name, "n": n, "strict": round(c / n, 3), "strict_ci": f"{lo:.2f}-{hi:.2f}",
                     "lenient": round(cp / n, 3), "lenient_ci": f"{lo2:.2f}-{hi2:.2f}"})
    acc = pd.DataFrame(rows)
    ws = float((g.C / g.n * g.w).sum()); wl = float(((g.C + g.P) / g.n * g.w).sum())
    print(acc.to_string()); print("weighted strict", round(ws, 3), "weighted lenient", round(wl, 3),
                                 "final codes:", n_final, "source:", vpath.name)
    acc.to_csv(out / "validation_accuracy.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
