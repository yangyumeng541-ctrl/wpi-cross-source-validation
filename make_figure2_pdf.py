"""Figure 2 as vector PDF (plus 600-dpi PNG/TIFF) from the original plotting code in dual_source_emergence.

Usage: python make_figure2_pdf.py <dual_source_emergence folder>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[1])
import make_figures as mf  # noqa: E402

mf.plt.rcParams["pdf.fonttype"] = 42
mf.OUT = HERE / "figures_source"


def save(fig, name):
    for ext in ("png", "tiff", "pdf"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(mf.OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight", facecolor="white", **kw)
    mf.plt.close(fig)


mf.save = save
mf.figure2()
print("saved Figure2_lead_lag (png, tiff, pdf)")
