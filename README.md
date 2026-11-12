# Cross-source validation of patent-based emerging technology identification (WPI submission)

Private working repository for the manuscript submitted to *World Patent Information*.
Keep it private during double-anonymised review: the title page, cover letter and `build_wpi.py` contain author details.

## Layout

| Path | Content |
|---|---|
| `manuscript_wpi.md` | Master text of the manuscript (edit this, then rebuild) |
| `build_wpi.py` | Builds the anonymised manuscript, title page, highlights and figure files |
| `build_cover_letter.py` | Builds the cover letter |
| `make_figure1_wpi.py`, `make_figure2_pdf.py` | Figure 1 (framework) and Figure 2 (lead–lag), PNG/TIFF/PDF |
| `make_supplement_wpi.py` | Builds `WPI_supplementary_materials.zip` (Tables S1–S4, Code S1) and Table S3 with family groups |
| `figures_source/` | Figure sources used by the build |
| `投稿终稿_20261112_第2版/` | Current submission package (upload these files) |
| `analysis/` | Snapshot of the analysis scripts (BERTopic run, projection, indicators, robustness, `wpi_checks.py`) |

## Rebuild

```
python make_figure1_wpi.py
python make_figure2_pdf.py <dual_source_emergence folder>
python make_supplement_wpi.py <dual_source_emergence folder> <patent table with simple_family_id>
python build_wpi.py
python build_cover_letter.py
```

## Data

Patent records were exported from IncoPat under a commercial licence and are **not** included.
OpenAlex publication metadata are openly available. The analysis scripts read their inputs from the
original project folder (`dual_source_emergence`) or from the paths given by `EC_PATENT_CORPUS`,
`EC_INCOPAT_EXPORT` and `EC_OPENALEX_PAPERS`.
