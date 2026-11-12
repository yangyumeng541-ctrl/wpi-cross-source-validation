"""Figure 1 for the WPI version: research framework with the cross-source validation layer.

Writes figures_source/Figure1_framework.png (+ .tiff), 600 dpi; build_wpi.py then copies it to Figure_1.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_source"
plt.rcParams.update({"font.family": "Arial", "font.size": 8})
INK, QUIET, EDGE, ACCENT = "#1a1a1a", "#555555", "#7a7a7a", "#2f6fbf"


def box(ax, x, y, w, h, title, lines, style="plain", fs=7.5):
    fc, ec, lw, ls = {"plain": ("white", EDGE, 0.8, "-"), "accent": ("#e8f0fa", ACCENT, 1.4, "-"),
                      "tint": ("#efefec", EDGE, 0.8, "-"), "dashed": ("white", EDGE, 0.8, "--")}[style]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    cx = x + w / 2
    if title:
        ax.text(cx, y + h - 0.28, title, ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)
    for i, (t, c) in enumerate(lines):
        yy = y + h - 0.58 - i * 0.25 if title else y + h / 2
        ax.text(cx, yy, t, ha="center", va="center", fontsize=fs, color=c)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=8))


def line(ax, xs, ys):
    ax.plot(xs, ys, color=EDGE, lw=0.8)


fig, ax = plt.subplots(figsize=(7.0, 7.0))
ax.set_xlim(0, 10); ax.set_ylim(0, 10.0); ax.axis("off")
L, R, W = 0.2, 5.7, 4.1
cl, cr = L + W / 2, R + W / 2
FULL = R + W - L

# 1 data
box(ax, L, 8.75, W, 1.05, "Patents · IncoPat",
    [("21,499 invention patent records, 2005–2023", INK), ("11,147 simple families (topic-assigned)", QUIET)])
box(ax, R, 8.75, W, 1.05, "Publications · OpenAlex",
    [("19,683 articles and reviews, 2005–2023", INK), ("Title + abstract (49% have abstracts)", QUIET)])
# 2 taxonomy and mapping
box(ax, L, 7.15, W, 1.15, "Fixed patent taxonomy",
    [("BERTopic: UMAP + HDBSCAN + c-TF-IDF", INK), ("22 technology topics, kept fixed", QUIET)])
box(ax, R, 7.15, W, 1.15, "Cross-source mapping",
    [("Sentence embeddings, nearest topic centroid", INK), ("P5 threshold: 23.9% of publications matched", QUIET)])
arrow(ax, cl, 8.75, cl, 8.3); arrow(ax, cr, 8.75, cr, 8.3)
arrow(ax, L + W, 7.72, R, 7.72)
ax.text(5.0, 7.85, "topic centroids", ha="center", fontsize=7.2, color=QUIET)

# 3 validation layer (band with three checks)
vw, gap = (FULL - 0.4) / 3, 0.2
vx = [L + i * (vw + gap) for i in range(3)]
cx = [x + vw / 2 for x in vx]
ax.add_patch(FancyBboxPatch((L, 5.0), FULL, 1.75, boxstyle="round,pad=0,rounding_size=0.12",
                            fc="#f4f8fd", ec=ACCENT, lw=0.6, ls=(0, (2, 2))))
ax.text((cx[0] + cx[1]) / 2, 6.55, "Cross-source validation", ha="center", va="center",
        fontsize=8.6, fontweight="bold", color=ACCENT)
box(ax, vx[0], 5.1, vw, 1.25, "Counting check",
    [("Patent records vs", INK), ("simple patent families", INK), ("earliest application kept", QUIET)],
    style="accent", fs=7.2)
box(ax, vx[1], 5.1, vw, 1.25, "Assignment check",
    [("220 publications coded manually", INK), ("66% correct, 28% adjacent", INK), ("T6 re-scored from core subject", QUIET)],
    style="accent", fs=7.2)
box(ax, vx[2], 5.1, vw, 1.25, "Mapping benchmark",
    [("TF-IDF baseline, P10 threshold,", INK), ("margin filters (P25, P50)", INK), ("same coded publications", QUIET)],
    style="accent", fs=7.2)
# taxonomy -> counting check; mapping -> assignment check and benchmark
line(ax, [cl, cl], [7.15, 6.95]); line(ax, [cl, cx[0]], [6.95, 6.95]); arrow(ax, cx[0], 6.95, cx[0], 6.35)
line(ax, [cr, cr], [7.15, 6.95]); line(ax, [cx[1], cx[2]], [6.95, 6.95])
arrow(ax, cx[1], 6.95, cx[1], 6.35); arrow(ax, cx[2], 6.95, cx[2], 6.35)

# 4 research questions
q = [(vx[0], "RQ1 Patent-only emergence", ["Growth, novelty, continuity,", "impact; entropy weights;", "Jenks natural breaks"]),
     (vx[1], "RQ2 Timing after validation", ["Median-year and cum-50% gaps", "→ science-push, industry-led,", "co-evolving, patent-dominated"]),
     (vx[2], "RQ3 Adding publications", ["Patent-only vs dual-source", "× combination rule", "× mapping × counting unit"])]
for x, t, ls in q:
    box(ax, x, 2.95, vw, 1.45, t, [(s, INK) for s in ls], fs=7.2)
# validation band feeds all three analyses
line(ax, [5.0, 5.0], [5.0, 4.7]); line(ax, [cx[0], cx[2]], [4.7, 4.7])
for c in cx:
    arrow(ax, c, 4.7, c, 4.4)

# 5 robustness and output
box(ax, L, 2.05, FULL, 0.5, None,
    [("Robustness: 8 specifications (thresholds, title-only, abstract subset, film, year shift) × 3 topic partitions", INK)],
    style="dashed", fs=7.2)
box(ax, L, 0.25, FULL, 1.3, "Technology intelligence output",
    [("Which judgements survive validation: stable ranks of core topics vs specification-dependent emerging labels", INK),
     ("Monitoring guidance per topic and checks for patent landscaping (Sections 4.5 and 5.3)", INK)],
    style="tint", fs=7.2)
for x in vx:
    line(ax, [x + vw / 2, x + vw / 2], [2.95, 2.55])
arrow(ax, 5.0, 2.05, 5.0, 1.55)

OUT.mkdir(exist_ok=True)
plt.rcParams["pdf.fonttype"] = 42
for ext in ("png", "tiff", "pdf"):
    kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
    fig.savefig(OUT / f"Figure1_framework.{ext}", dpi=600, bbox_inches="tight", facecolor="white", **kw)
print("saved")
