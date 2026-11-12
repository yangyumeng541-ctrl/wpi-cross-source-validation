#!/usr/bin/env python3
"""Dual-source (patent + paper) emerging-topic analysis for electronic ceramics.

RQ1  patent BERTopic topics are taken as fixed input (EC_BERTopic_Full_Run.py, 21,499 patents).
RQ2  papers are projected onto the patent topics; paper-vs-patent lead-lag per topic.
RQ3  ablation: emerging-topic indicators from patents only vs patents + papers
     (and papers only as a reference arm).

Indicators follow Wang & Wu (2026, Systems 14:1040): growth (eq. 1), novelty (eq. 2),
continuity (eq. 3), impact (eq. 4, log citations, scaled within source), entropy
weights (eqs. 8-13) and a three-class Jenks natural-breaks cut.

Usage:
    python ds_pipeline.py --rq1-dir <folder with BERTopic_Patent_Assignments_21499.csv
                                     and Patent_Embeddings_384d.npy> --out outputs/main
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
# Input locations: relative to this folder by default, overridable by environment variables
# or the matching command-line options (--patent-corpus, --incopat, --papers).
DEFAULTS = {
    "patent_corpus": os.environ.get("EC_PATENT_CORPUS", str(HERE / "rq1_local" / "in" / "EC_BERTopic_Input_21499.csv")),
    "incopat": os.environ.get("EC_INCOPAT_EXPORT", str(HERE / "data" / "incopat_export.xlsx")),   # licensed, not shared
    "papers": os.environ.get("EC_OPENALEX_PAPERS", str(PROJECT / "openalex_data" / "openalex_papers_2005_2023.csv")),
}
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
YEARS = np.arange(2005, 2024)
ACADEMIC_RE = re.compile(r"大学|学院|研究院|研究所|科学院|University|Institute|College|Academy", re.I)


# ------------------------------------------------------------------ data
def split_title(doc: str) -> str:
    """Patent documents are 'title title abstract'; recover the title."""
    words = doc.split()
    for n in range(1, min(60, len(words) // 2) + 1):
        if words[:n] == words[n:2 * n]:
            return " ".join(words[:n])
    return " ".join(words[:15])


def load_patents(args, cache: Path) -> pd.DataFrame:
    corpus = pd.read_csv(args.patent_corpus, encoding="utf-8-sig")
    assign = pd.read_csv(Path(args.rq1_dir) / "BERTopic_Patent_Assignments_21499.csv", encoding="utf-8-sig")
    assert (corpus["excel_row"].values == assign["excel_row"].values).all(), "row order differs from RQ1"
    pkl = cache / "incopat_subset.pkl"
    if pkl.exists():
        raw = pd.read_pickle(pkl)
    else:
        raw = pd.read_excel(args.incopat, usecols=["公开（公告）号", "被引证次数", "申请人"])
        raw = raw.drop_duplicates("公开（公告）号")
        raw.to_pickle(pkl)
    df = corpus.merge(raw, left_on="publication_number", right_on="公开（公告）号", how="left")
    assert len(df) == len(corpus)
    df["topic"] = assign["bertopic_topic"].values
    df["year"] = df["application_year"].astype(int)
    df["cites"] = df["被引证次数"].fillna(0).astype(float)   # blank = no recorded forward citation
    df["title"] = df["document"].map(split_title)
    df["cn"] = df["applicant_country_export"].eq("中国")
    df["academic"] = df["申请人"].fillna("").str.contains(ACADEMIC_RE)
    df["source"] = "patent"
    return df


def load_papers(path: str) -> pd.DataFrame:
    p = pd.read_csv(path)
    p["year"] = p["publication_year"].astype(int)
    p = p[p["year"].between(YEARS[0], YEARS[-1])].copy()
    p["title"] = p["title"].fillna("").str.strip()
    abst = p["abstract"].fillna("").str.strip().str[:2500]
    p["has_abs"] = abst.str.len() >= 50
    # same document shape as the patent corpus: title twice + abstract
    p["document"] = np.where(p["has_abs"], p["title"] + " " + p["title"] + " " + abst,
                             p["title"] + " " + p["title"])
    p["cites"] = p["cited_by_count"].fillna(0).astype(float)
    p["cn"] = p["author_countries"].fillna("").str.contains(r"\bCN\b")
    p["film"] = p["title_exclusion_flag"].fillna("").str.contains("film")
    p["source"] = "paper"
    return p.reset_index(drop=True)


def embed(texts, cache_file: Path):
    if cache_file.exists():
        e = np.load(cache_file)
        if len(e) == len(texts):
            return e
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    e = model.encode(list(texts), batch_size=64, show_progress_bar=True,
                     normalize_embeddings=True, convert_to_numpy=True)
    np.save(cache_file, e)
    return e


# ------------------------------------------------------------------ projection
def centroids(emb, topics):
    ids = sorted(t for t in set(topics) if t != -1)
    C = np.vstack([emb[topics == t].mean(0) for t in ids])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    return ids, C


def project(pat_emb, pat_topics, pap_emb, pct=5.0):
    """Nearest patent-topic centroid; accept if similarity >= the pct-th percentile of
    the patents' own similarity to that centroid (topic-specific threshold)."""
    ids, C = centroids(pat_emb, pat_topics)
    idx = {t: i for i, t in enumerate(ids)}
    own = np.array([pat_emb[k] @ C[idx[t]] if t != -1 else np.nan for k, t in enumerate(pat_topics)])
    thr = {t: np.nanpercentile(own[pat_topics == t], pct or 0) for t in ids}
    S = pap_emb @ C.T
    best = S.argmax(1)
    sim = S[np.arange(len(S)), best]
    topic = np.array([ids[b] for b in best])
    ok = np.ones(len(sim), bool) if pct is None else sim >= np.array([thr[t] for t in topic])
    return np.where(ok, topic, -1), sim, thr


# ------------------------------------------------------------------ indicators
def annual(years, topics, ids):
    tab = pd.crosstab(pd.Series(topics, name="topic"), pd.Series(years, name="year"))
    return tab.reindex(index=ids, columns=YEARS, fill_value=0)


def indicators(docs: pd.DataFrame, ids):
    """docs: columns topic, year, imp (impact per document already scaled within source)."""
    d = docs[docs["topic"] != -1]
    N = annual(d["year"], d["topic"], ids).values.astype(float)
    T = N.shape[1]
    growth = ((N[:, 1:] - N[:, :-1]) / (N[:, :-1] + 1)).sum(1) / (T - 1)
    novelty = d.groupby("topic")["year"].mean().reindex(ids).values
    cont = np.minimum(N[:, 1:], N[:, :-1]).sum(1) / np.maximum(N.sum(1), 1)
    impact = d.groupby("topic")["imp"].mean().reindex(ids).values
    out = pd.DataFrame({"topic": ids, "n_docs": N.sum(1).astype(int), "growth": growth,
                        "novelty": novelty, "continuity": cont, "impact": impact})
    return out


def entropy_score(ind: pd.DataFrame, cols=("growth", "novelty", "continuity", "impact")):
    X = ind[list(cols)].astype(float).fillna(0).values
    Z = (X - X.min(0)) / np.where(np.ptp(X, 0) == 0, 1, np.ptp(X, 0))
    P = Z / np.where(Z.sum(0) == 0, 1, Z.sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = -np.nansum(np.where(P > 0, P * np.log(P), 0), 0) / np.log(len(Z))
    w = (1 - e) / (1 - e).sum()
    res = ind.copy()
    for j, c in enumerate(cols):
        res[c + "_z"] = Z[:, j]
    res["score"] = Z @ w
    return res, dict(zip(cols, w))


def jenks_breaks(values, k=3):
    """Fisher-Jenks optimal breaks (exact DP); returns lower bounds of classes 2..k."""
    x = np.sort(np.asarray(values, float))
    n = len(x)
    cs, cs2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x ** 2)])
    ssd = lambda i, j: cs2[j] - cs2[i] - (cs[j] - cs[i]) ** 2 / (j - i)   # x[i:j]
    D = np.full((k + 1, n + 1), np.inf); D[0, 0] = 0
    B = np.zeros((k + 1, n + 1), int)
    for c in range(1, k + 1):
        for j in range(c, n + 1):
            for i in range(c - 1, j):
                v = D[c - 1, i] + ssd(i, j)
                if v < D[c, j]:
                    D[c, j], B[c, j] = v, i
    cuts, j = [], n
    for c in range(k, 1, -1):
        j = B[c, j]; cuts.append(x[j])
    return sorted(cuts)


def emerging(res):
    cut = jenks_breaks(res["score"], 3)[-1]
    return set(res.loc[res["score"] >= cut, "topic"]), cut


def scale_impact(df):
    """eq. 4 with within-source scaling: log(1+c) divided by the source maximum."""
    li = np.log1p(df["cites"])
    return li / df.groupby("source")["cites"].transform(lambda s: np.log1p(s).max() or 1)


IND_COLS = ["growth", "novelty", "continuity", "impact"]


def minmax_within(ind, ok):
    """Min-max each indicator across the eligible topics of one source; NaN elsewhere."""
    X = ind.loc[ok, IND_COLS].astype(float)
    Z = (X - X.min()) / (X.max() - X.min()).replace(0, 1)
    out = pd.DataFrame(np.nan, index=ind.index, columns=IND_COLS)
    out.loc[ok] = Z.values
    return out


def run_arms(pat, pap, ids, min_docs=30):
    """Arms:
    patent_only          indicators from patents (RQ1 arm)
    patent_paper         MAIN dual-source arm: each indicator min-max normalised within source,
                         then averaged; a topic with < min_docs papers has scientific signal 0
    patent_paper_avail   as above, but averaging only over sources the topic has (no penalty)
    patent_paper_pooled  Wang & Wu style: patent and paper counts pooled before the indicators
    paper_only           indicators from papers (topics with >= min_docs papers)
    """
    allp = pd.concat([pat[["topic", "year", "cites", "source"]], pap[["topic", "year", "cites", "source"]]],
                     ignore_index=True)
    allp["imp"] = scale_impact(allp)
    ind_p = indicators(allp[allp.source == "patent"], ids)
    ind_a = indicators(allp[allp.source == "paper"], ids)
    ok_p, ok_a = ind_p["n_docs"] >= min_docs, ind_a["n_docs"] >= min_docs
    zp, za = minmax_within(ind_p, ok_p), minmax_within(ind_a, ok_a)

    def combined(fill_zero):
        za_use = za.fillna(0) if fill_zero else za
        Z = pd.concat([zp, za_use]).groupby(level=0).mean()   # mean over available sources
        ind = ind_p[["topic"]].copy()
        ind["n_docs"] = ind_p["n_docs"] + ind_a["n_docs"]
        ind[IND_COLS] = Z.loc[ind.index, IND_COLS].values
        ind.loc[~ok_p, "n_docs"] = 0                           # patent side must be scorable
        return ind

    arm_ind = {"patent_only": ind_p, "patent_paper": combined(True),
               "patent_paper_avail": combined(False),
               "patent_paper_pooled": indicators(allp, ids), "paper_only": ind_a}
    out, weights, sets, cuts = {}, {}, {}, {}
    for name, ind in arm_ind.items():
        # topics with too few documents in an arm cannot be scored in that arm
        ok = ind["n_docs"] >= min_docs
        res, w = entropy_score(ind[ok].reset_index(drop=True))
        sets[name], cuts[name] = emerging(res)
        res = pd.concat([res, ind[~ok]], ignore_index=True)
        res["emerging"] = res["topic"].isin(sets[name])
        res["rank"] = res["score"].rank(ascending=False, method="min")
        out[name], weights[name] = res, w
    return out, weights, sets, cuts


def compare_arms(out, sets, a="patent_only", b="patent_paper"):
    from scipy.stats import spearmanr, kendalltau
    m = out[a][["topic", "score"]].merge(out[b][["topic", "score"]], on="topic", suffixes=("_a", "_b")).dropna()
    A, B = sets[a], sets[b]
    return {"arm_a": a, "arm_b": b, "n_emerging_a": len(A), "n_emerging_b": len(B),
            "jaccard": round(len(A & B) / max(len(A | B), 1), 3),
            "spearman": round(spearmanr(m.score_a, m.score_b)[0], 3),
            "kendall": round(kendalltau(m.score_a, m.score_b)[0], 3),
            "kept": sorted(A & B), "added": sorted(B - A), "dropped": sorted(A - B)}


# ------------------------------------------------------------------ RQ2 lead-lag
def cum50_year(counts):
    c = np.cumsum(counts)
    return YEARS[np.searchsorted(c, c[-1] / 2)] if c[-1] else np.nan


def lead_lag(pat, pap, ids, min_papers=30, min_ratio=0.05, max_lag=4, reps=1000, seed=20261107):
    """Timing differences are reported relative to the corpus-wide baseline
    (median paper year - median patent year over all matched records), so a topic is
    'early' only if its papers lead its patents by more than the two corpora differ overall."""
    rng = np.random.default_rng(seed)
    base = np.median(pap.loc[pap.topic != -1, "year"]) - np.median(pat.loc[pat.topic != -1, "year"])
    P = annual(pat.year, pat.topic, ids); A = annual(pap.year, pap.topic, ids)
    # within-source shares remove field-level growth of each source
    Ps = P / pat.groupby("year").size().reindex(YEARS).values
    As = A / pap.groupby("year").size().reindex(YEARS).values
    rows = []
    for t in ids:
        yp = pat.loc[pat.topic == t, "year"].values
        ya = pap.loc[pap.topic == t, "year"].values
        r = {"topic": t, "n_patents": len(yp), "n_papers": len(ya),
             "paper_patent_ratio": len(ya) / max(len(yp), 1), "baseline_diff": base}
        if len(ya) < min_papers or r["paper_patent_ratio"] < min_ratio:
            r["type"] = "patent-dominated"
        if len(ya) == 0:
            rows.append(r); continue
        # <0: papers earlier than patents, beyond the corpus-wide difference
        r["median_diff"] = np.median(ya) - np.median(yp) - base
        boots = [np.median(rng.choice(ya, len(ya))) - np.median(rng.choice(yp, len(yp))) - base
                 for _ in range(reps)]
        r["median_diff_lo"], r["median_diff_hi"] = np.percentile(boots, [2.5, 97.5])
        r["cum50_diff"] = cum50_year(A.loc[t].values) - cum50_year(P.loc[t].values) - base
        x, y = np.diff(As.loc[t].values), np.diff(Ps.loc[t].values)
        best, bestc = 0, -np.inf
        for L in range(-max_lag, max_lag + 1):   # L>0: paper change at t precedes patent change at t+L
            xs, ys = (x[:len(x) - L], y[L:]) if L >= 0 else (x[-L:], y[:len(y) + L])
            if len(xs) > 5 and np.std(xs) > 0 and np.std(ys) > 0:
                c = np.corrcoef(xs, ys)[0, 1]
                if c > bestc:
                    best, bestc = L, c
        r["xcorr_best_lag"], r["xcorr_r"] = best, bestc
        if r.get("type") == "patent-dominated":
            pass
        elif r["median_diff_hi"] < 0 and r["cum50_diff"] <= -1:
            r["type"] = "science-push"
        elif r["median_diff_lo"] > 0 and r["cum50_diff"] >= 1:
            r["type"] = "industry-led"
        else:
            r["type"] = "co-evolving"
        rows.append(r)
    ll = pd.DataFrame(rows)
    desc_p = pat[pat.topic != -1].groupby("topic").agg(patent_cn_share=("cn", "mean"),
                                                       patent_academic_share=("academic", "mean"))
    desc_a = pap[pap.topic != -1].groupby("topic").agg(paper_cn_share=("cn", "mean"))
    return ll.merge(desc_p, on="topic", how="left").merge(desc_a, on="topic", how="left")


# ------------------------------------------------------------------ main
def analyse(pat, pap, ids, label):
    out, weights, sets, cuts = run_arms(pat, pap, ids)
    comp = [compare_arms(out, sets)] + [compare_arms(out, sets, "patent_only", b) for b in
                                        ("patent_paper_avail", "patent_paper_pooled", "paper_only")]
    ll = lead_lag(pat, pap, ids)
    return {"label": label, "out": out, "weights": weights, "sets": sets, "cuts": cuts,
            "comp": comp, "ll": ll, "matched_share": float((pap.topic != -1).mean()),
            "n_papers": len(pap)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq1-dir", required=True)
    ap.add_argument("--out", default=str(HERE / "outputs" / "main"))
    # main specification: T7 (one-applicant template cluster of microwave dielectrics) merged into T3;
    # pass --merge none for the original 23 topics
    ap.add_argument("--merge", default="7:3", help="topic merges after RQ1, e.g. '7:3,19:10' (source:target)")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), default=v)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = HERE / "cache"; cache.mkdir(exist_ok=True)

    pat = load_patents(args, cache)
    if args.merge and args.merge.lower() != "none":
        mapping = {int(a): int(b) for a, b in (p.split(":") for p in args.merge.split(","))}
        pat["topic"] = pat["topic"].replace(mapping)
        print("merged topics:", mapping)
    pap = load_papers(args.papers)
    rq1 = Path(args.rq1_dir)
    pat_emb = np.load(rq1 / "Patent_Embeddings_384d.npy")
    assert len(pat_emb) == len(pat)
    pap_emb = embed(pap["document"], cache / "paper_doc_emb.npy")
    pat_title_emb = embed(pat["title"], cache / "patent_title_emb.npy")
    pap_title_emb = embed(pap["title"], cache / "paper_title_emb.npy")
    topics = pat["topic"].values
    ids = sorted(t for t in set(topics) if t != -1)

    # ---- main projection
    pap["topic"], pap["sim"], thr = project(pat_emb, topics, pap_emb, 5)
    runs = {"main": analyse(pat, pap, ids, "Main: title+abstract, topic-specific P5 threshold")}

    # ---- robustness variants
    def variant(name, label, papers):
        runs[name] = analyse(pat, papers, ids, label)

    for pct in (1, 10):
        q = pap.copy(); q["topic"], q["sim"], _ = project(pat_emb, topics, pap_emb, pct)
        variant(f"thr_p{pct}", f"Threshold P{pct}", q)
    q = pap.copy(); q["topic"], q["sim"], _ = project(pat_emb, topics, pap_emb, None)
    variant("thr_none", "No threshold (every paper to its nearest topic)", q)
    q = pap.copy(); q["topic"], q["sim"], _ = project(pat_title_emb, topics, pap_title_emb, 5)
    variant("title_only", "Title-only on both sides (topic labels fixed)", q)
    variant("abstract_subset", "Papers with abstracts only", pap[pap.has_abs].copy())
    variant("no_film", "Film-flagged papers excluded", pap[~pap.film].copy())
    q = pap.copy(); q["year"] = q["year"] - 1
    q = q[q.year >= YEARS[0]]
    variant("paper_year_minus1", "Paper year shifted -1 (publication-lag proxy)", q)

    save(runs, pat, pap, thr, out)


def save(runs, pat, pap, thr, out: Path):
    m = runs["main"]
    with pd.ExcelWriter(out / "dual_source_results.xlsx") as xw:
        for arm, res in m["out"].items():
            res.sort_values("score", ascending=False).to_excel(xw, sheet_name=f"RQ3_{arm}", index=False)
        pd.DataFrame(m["comp"]).to_excel(xw, sheet_name="RQ3_comparison", index=False)
        pd.DataFrame(m["weights"]).T.to_excel(xw, sheet_name="RQ3_entropy_weights")
        m["ll"].to_excel(xw, sheet_name="RQ2_lead_lag", index=False)
        cov = pap.groupby("topic").size().rename("papers").reset_index()
        cov["threshold_P5"] = cov["topic"].map(thr)
        cov.to_excel(xw, sheet_name="Projection_coverage", index=False)
        rob = []
        for k, r in runs.items():
            c = r["comp"][0]
            types = r["ll"]["type"].value_counts().to_dict()
            rob.append({"variant": k, "label": r["label"], "papers": r["n_papers"],
                        "matched_share": round(r["matched_share"], 3),
                        "emerging_patent_only": sorted(r["sets"]["patent_only"]),
                        "emerging_patent_paper": sorted(r["sets"]["patent_paper"]),
                        "emerging_pp_avail": sorted(r["sets"]["patent_paper_avail"]),
                        "emerging_pp_pooled": sorted(r["sets"]["patent_paper_pooled"]),
                        "emerging_paper_only": sorted(r["sets"]["paper_only"]),
                        "jaccard_P_vs_PP": c["jaccard"], "spearman_P_vs_PP": c["spearman"],
                        "added": c["added"], "dropped": c["dropped"],
                        **{f"n_{t}": n for t, n in types.items()}})
        rob = pd.DataFrame(rob)
        rob.to_excel(xw, sheet_name="Robustness", index=False)
        # stability of the RQ2 classification of each topic across variants
        st = pd.DataFrame({k: r["ll"].set_index("topic")["type"] for k, r in runs.items()})
        st.to_excel(xw, sheet_name="RQ2_type_stability")
        # how often each topic is emerging in each arm across all specifications
        freq = pd.DataFrame({arm: pd.Series([t for r in runs.values() for t in r["sets"][arm]]).value_counts()
                             for arm in m["sets"]}).fillna(0).astype(int)
        freq.index.name = "topic"
        freq.sort_index().to_excel(xw, sheet_name="RQ3_emerging_frequency")
    pap[["openalex_id", "year", "title", "has_abs", "film", "cn", "topic", "sim"]].to_csv(
        out / "paper_topic_assignments.csv", index=False, encoding="utf-8-sig")
    summary = {k: {"label": r["label"], "matched_share": r["matched_share"],
                   "weights": r["weights"], "cuts": r["cuts"],
                   "sets": {a: sorted(map(int, s)) for a, s in r["sets"].items()},
                   "comparison": r["comp"],
                   "rq2_types": r["ll"]["type"].value_counts().to_dict()} for k, r in runs.items()}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                      encoding="utf-8")
    figures(m, out)
    print(json.dumps(summary["main"], ensure_ascii=False, indent=1, default=float))


def figures(m, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ll = m["ll"].dropna(subset=["median_diff"]).sort_values("median_diff")
    colors = {"science-push": "#2a7ab9", "industry-led": "#d1495b", "co-evolving": "#8c8c8c",
              "patent-dominated": "#d9d9d9"}
    fig, ax = plt.subplots(figsize=(7, 10))
    y = np.arange(len(ll))
    ax.errorbar(ll.median_diff, y, xerr=[ll.median_diff - ll.median_diff_lo, ll.median_diff_hi - ll.median_diff],
                fmt="none", ecolor="#bbbbbb", lw=1)
    ax.scatter(ll.median_diff, y, c=ll["type"].map(colors), s=28, zorder=3)
    em = m["sets"]["patent_only"]
    ax.set_yticks(y, [f"T{t}{' *' if t in em else ''}" for t in ll.topic], fontsize=7)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Median paper year − median patent year, minus corpus baseline (negative = papers earlier)")
    ax.set_title("RQ2 science–technology lead-lag by patent topic (* = emerging, patent-only)")
    for k, c in colors.items():
        ax.scatter([], [], c=c, label=k)
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_rq2_lead_lag.png", dpi=300); plt.close(fig)

    a, b = m["out"]["patent_only"], m["out"]["patent_paper"]
    mm = a[["topic", "score"]].merge(b[["topic", "score"]], on="topic", suffixes=("_p", "_pp"))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(mm.score_p, mm.score_pp, s=18, c="#555")
    for _, r in mm.iterrows():
        ax.annotate(int(r.topic), (r.score_p, r.score_pp), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axvline(m["cuts"]["patent_only"], ls="--", c="#2a7ab9", lw=0.8)
    ax.axhline(m["cuts"]["patent_paper"], ls="--", c="#d1495b", lw=0.8)
    lim = [min(mm.score_p.min(), mm.score_pp.min()) - .02, max(mm.score_p.max(), mm.score_pp.max()) + .02]
    ax.plot(lim, lim, c="#ccc", lw=0.6)
    ax.set_xlabel("Composite score, patents only"); ax.set_ylabel("Composite score, patents + papers")
    ax.set_title("RQ3 ablation: dashed lines = Jenks emerging cut")
    fig.tight_layout(); fig.savefig(out / "fig_rq3_ablation_scores.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
