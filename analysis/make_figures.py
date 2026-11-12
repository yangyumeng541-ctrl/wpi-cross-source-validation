"""Publication figures for the Systems submission (600 dpi PNG + TIFF).

Figure 1: research framework. Figure 2: lead-lag by topic, read from the main run.
Usage: python make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_600dpi"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "svg.fonttype": "none"})
INK, QUIET, EDGE, ACCENT, MUTED = "#1a1a1a", "#555555", "#7a7a7a", "#2f6fbf", "#b8b8b0"
LABELS = {12: "Potassium sodium niobate (KNN)", 18: "Ceramic dielectric filters", 6: "Dielectric energy storage",
          11: "Lead-free piezoelectrics", 21: "Strontium titanate and BST", 3: "Microwave dielectrics",
          8: "BaTiO3-based capacitor dielectrics", 2: "Lead-based (PZT) piezoelectrics",
          13: "Glass-ceramic and LTCC dielectrics"}


def save(fig, name):
    for ext in ("png", "tiff"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def box(ax, x, y, w, h, title, lines, accent=False, dashed=False, tint=False):
    fc = "#e8f0fa" if accent else ("#efefec" if tint else "white")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ACCENT if accent else EDGE, lw=1.4 if accent else 0.8,
                                ls="--" if dashed else "-"))
    cx = x + w / 2
    if title:
        ax.text(cx, y + h - 0.3, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
    for i, (t, c) in enumerate(lines):
        yy = y + h - 0.62 - i * 0.27 if title else y + h / 2
        ax.text(cx, yy, t, ha="center", va="center", fontsize=7.5, color=c)


def arrow(ax, x0, y0, x1, y1, head=True):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>" if head else "-", color=EDGE, lw=0.8, shrinkA=0, shrinkB=0,
                                mutation_scale=8))


def figure1():
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
    L, R, W = 0.2, 5.7, 4.1
    cl, cr = L + W / 2, R + W / 2
    box(ax, L, 6.1, W, 1.15, "Patents · IncoPat",
        [("21,499 invention patents, 2005–2023", INK), ("English title + abstract", QUIET)])
    box(ax, R, 6.1, W, 1.15, "Publications · OpenAlex",
        [("19,683 articles and reviews, 2005–2023", INK), ("Title + abstract (49% have abstracts)", QUIET)])
    box(ax, L, 5.2, R + W - L, 0.5, None,
        [("Shared embedding space: all-MiniLM-L6-v2, same document format (title twice + abstract)", INK)], tint=True)
    box(ax, L, 3.7, W, 1.15, "BERTopic on patents",
        [("UMAP + HDBSCAN + c-TF-IDF", INK), ("22 topics, kept fixed", QUIET)])
    box(ax, R, 3.7, W, 1.15, "Projection of publications",
        [("Nearest topic centroid, P5 threshold", INK), ("23.9% of publications matched", INK)], accent=True)
    q = [(0.2, "RQ1 Patent-only emergence", ["Growth, novelty, continuity,", "impact; entropy weights;", "Jenks natural breaks"]),
         (3.45, "RQ2 Timing", ["Median-year and cum-50% gaps", "plus cross-correlation", "→ four topic types"]),
         (6.7, "RQ3 Ablation", ["Patent-only vs dual-source", "(within-source normalised)", "+ pooled and paper-only arms"])]
    for x, t, ls in q:
        box(ax, x, 1.35, 3.1, 1.45, t, [(s, INK) for s in ls])
    box(ax, L, 0.2, R + W - L, 0.6, None,
        [("Robustness: 8 specifications (thresholds, title-only, abstract subset, film, year shift) × 3 topic partitions", INK)],
        dashed=True)
    for c in (cl, cr):
        arrow(ax, c, 6.1, c, 5.7)
        arrow(ax, c, 5.2, c, 4.85)
    arrow(ax, L + W, 4.27, R, 4.27)
    ax.text(5.0, 4.4, "centroids", ha="center", fontsize=7.5, color=QUIET)
    arrow(ax, 1.75, 3.7, 1.75, 2.8)
    ax.plot([3.6, 3.6, 8.25], [3.7, 3.3, 3.3], color=EDGE, lw=0.8)
    ax.plot([6.6, 6.6], [3.7, 3.3], color=EDGE, lw=0.8)
    arrow(ax, 5.0, 3.3, 5.0, 2.8)
    arrow(ax, 8.25, 3.3, 8.25, 2.8)
    for x in (1.75, 5.0, 8.25):
        ax.plot([x, x], [1.35, 0.8], color=EDGE, lw=0.8)
    save(fig, "Figure1_framework")


def figure2():
    ll = pd.read_excel(HERE / "outputs" / "main" / "dual_source_results.xlsx", sheet_name="RQ2_lead_lag")
    ll = ll[ll["type"].isin(["science-push", "industry-led"])].copy()
    ll["order"] = ll["median_diff"]
    ll = ll.sort_values(["order", "topic"], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, r in ll.iterrows():
        c = ACCENT if r["type"] == "science-push" else "#8c8c84"
        ax.plot([r.median_diff_lo, r.median_diff_hi], [i, i], color=c, lw=2, alpha=0.55, solid_capstyle="butt")
        ax.plot(r.median_diff, i, "o", color=c, ms=6, zorder=3)
    ax.set_yticks(range(len(ll)), [f"T{int(t)}  {LABELS.get(int(t), '')}" for t in ll.topic])
    ax.invert_yaxis()
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlim(-7, 6); ax.set_xticks(range(-6, 7, 2), [f"+{v}" if v > 0 else str(v) for v in range(-6, 7, 2)])
    ax.set_xlabel("Median publication year − median patent year, net of corpus offset (years)")
    ax.grid(axis="x", color="#e2e2e2", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.text(-0.15, -0.9, "Publications earlier", ha="right", fontsize=7.5, color=QUIET)
    ax.text(0.15, -0.9, "Patents earlier", ha="left", fontsize=7.5, color=QUIET)
    # T6 re-estimated on publications whose title/abstract name its core subject (t6_core_check.py)
    i6 = int(ll.index[ll.topic == 6][0])
    ax.plot([0, 1], [i6 + 0.28, i6 + 0.28], color="#444", lw=1.2)
    ax.plot(0, i6 + 0.28, "D", mfc="white", mec="#444", ms=5, zorder=3)
    ax.plot([], [], "o", color=ACCENT, label="Science-push"); ax.plot([], [], "o", color="#8c8c84", label="Industry-led")
    ax.plot([], [], "D", mfc="white", mec="#444", ms=5, label="T6, core-subject publications only")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    save(fig, "Figure2_lead_lag")


if __name__ == "__main__":
    figure1()
    figure2()
    print("saved to", OUT)
