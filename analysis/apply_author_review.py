"""Write the author's review of the validation sample into projection_validation.xlsx.

All AI pre-codes were checked by the author; five were changed (sample numbers below).
"""
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
F = HERE / "outputs" / "revision" / "projection_validation.xlsx"
CHANGES = {21: "C", 36: "C", 44: "W", 145: "C", 161: "W"}   # sample no. -> author's code

sheets = pd.read_excel(F, sheet_name=None)
s = sheets["sample"]
s["author_label (C/P/W)"] = s["claude_prelabel"]
s["author_note"] = s["author_note"].astype("object").where(s["author_note"].notna(), "")
for no, code in CHANGES.items():
    i = s.index[s["no"] == no][0]
    s.loc[i, "author_note"] = f"changed by author from {s.loc[i, 'claude_prelabel']} to {code}"
    s.loc[i, "author_label (C/P/W)"] = code
    if code == "C":
        s.loc[i, "better_topic"] = ""
sheets["sample"] = s
with pd.ExcelWriter(F) as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name, index=False)
c = s["author_label (C/P/W)"].value_counts()
print(c.to_dict(), {k: round(v / len(s), 3) for k, v in c.items()})
t6 = s[s.assigned_topic.str.startswith("T6 ")]["author_label (C/P/W)"].value_counts().to_dict()
print("T6", t6)
