"""Cache paper document/title embeddings and patent title embeddings before the main run."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ds_pipeline as dp

cache = dp.HERE / "cache"
cache.mkdir(exist_ok=True)
pap = dp.load_papers(dp.DEFAULTS["papers"])
corpus = pd.read_csv(dp.DEFAULTS["patent_corpus"], encoding="utf-8-sig")
titles = corpus["document"].map(dp.split_title)
print("paper docs", len(pap), "with abstract", int(pap.has_abs.sum()))
print("example patent titles:", list(titles[:3]))
dp.embed(pap["document"], cache / "paper_doc_emb.npy")
dp.embed(pap["title"], cache / "paper_title_emb.npy")
dp.embed(titles, cache / "patent_title_emb.npy")
print("done")
