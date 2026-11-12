"""Write the projection-validation workbook with the AI pre-labels (Section 3.3) for the author to review.

C = assigned topic fits the publication's main subject
P = adjacent: right material family, but another patent topic fits better
W = wrong topic
Usage: python validation_prelabel.py outputs/revision/validation_sample_raw.csv outputs/revision/projection_validation.xlsx
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
LAB = {0: "MLCC structure", 1: "Terminations/plating", 2: "Lead-based PZT piezo", 3: "Microwave dielectrics",
       4: "Thermistors/varistors", 5: "Conductive pastes", 6: "Dielectric energy storage/relaxor",
       8: "BaTiO3 capacitor dielectrics", 9: "Dielectric compositions (TDK)", 10: "Laminated-capacitor dielectrics",
       11: "Lead-free piezo", 12: "KNN piezo", 13: "Glass-ceramic/LTCC", 14: "Ceramic packages",
       15: "Dielectric porcelain microstructure", 16: "Semiconducting ceramics", 17: "Ionic/other functional",
       18: "Dielectric filters/metallization", 19: "MLCC dielectric compositions", 20: "Dielectric porcelain (TDK)",
       21: "SrTiO3/BST dielectrics", 22: "Ceramic insulation wires/cables"}
P = {1: 8, 2: 11, 6: 2, 7: 11, 10: 2, 11: 8, 15: 11, 19: 8, 20: 13, 23: 8, 27: 2, 30: 11, 37: 11, 43: 2, 47: 11,
     48: 2, 52: 8, 59: 11, 61: 21, 64: 11, 71: 11, 72: 2, 76: 2, 82: 11, 83: 8, 84: 8, 85: 11, 88: 2, 92: 2, 99: 11,
     100: 11, 101: 11, 105: 13, 110: 3, 111: 11, 117: 11, 119: 12, 122: 13, 124: 17, 130: 2, 137: 11, 142: 11,
     144: 11, 153: 17, 157: 8, 160: 8, 161: 11, 162: 11, 164: 8, 167: 11, 170: 11, 171: 11, 172: 11, 178: 11,
     181: 11, 182: 1, 183: 2, 184: 17, 186: 11, 187: 11, 190: 17, 191: 11, 195: 11, 209: 13, 219: 11}
W = {22: None, 35: 3, 44: None, 70: 3, 96: None, 104: None, 126: None, 152: 8, 177: None, 197: None, 211: 2, 215: None}

s = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
code = ["W" if i in W else "P" if i in P else "C" for i in s.index]
better = [W.get(i) if i in W else P.get(i) for i in s.index]
out = pd.DataFrame({
    "no": s.index + 1, "openalex_id": s.openalex_id, "year": s.year,
    "assigned_topic": [f"T{t} {LAB[t]}" for t in s.topic], "similarity": s.sim.round(3),
    "title": s.title, "abstract_first_400": s.abstract.fillna(""),
    "claude_prelabel": code,
    "better_topic": [f"T{b} {LAB[b]}" if b is not None and b == b else ("none (outside taxonomy)" if c == "W" else "")
                     for b, c in zip(better, code)],
    "author_label (C/P/W)": "", "author_note": "",
})
summ = out.assign(topic=s.topic.values).groupby("topic").agg(
    n=("no", "size"), C=("claude_prelabel", lambda x: (x == "C").sum()),
    P=("claude_prelabel", lambda x: (x == "P").sum()), W=("claude_prelabel", lambda x: (x == "W").sum()))
summ["strict_acc"] = (summ.C / summ.n).round(3)
summ["lenient_acc"] = ((summ.C + summ.P) / summ.n).round(3)
tot = pd.DataFrame([{"n": len(out), "C": (out.claude_prelabel == "C").sum(), "P": (out.claude_prelabel == "P").sum(),
                     "W": (out.claude_prelabel == "W").sum()}], index=["all"])
tot["strict_acc"] = round(tot.C.iloc[0] / tot.n.iloc[0], 3)
tot["lenient_acc"] = round((tot.C.iloc[0] + tot.P.iloc[0]) / tot.n.iloc[0], 3)
summ = pd.concat([summ.rename(index=lambda t: f"T{t}"), tot])
guide = pd.DataFrame({"说明": [
    "每行是一篇被投影到专利主题的论文（按主题分层随机抽样，种子 20261109）。",
    "C = 主题正确：论文主要内容与该专利主题一致。",
    "P = 相邻：材料体系对得上，但另一个专利主题更合适（better_topic 列给出建议）。",
    "W = 错误：主题不对，或论文不属于专利主题体系（如超导、地聚物）。",
    "claude_prelabel 是 Claude 的预标注；请在 author_label 列填你的判断（同意可直接复制），有疑问写在 author_note。",
    "复核完成后把文件发回，论文里报告的准确率以你的标注为准。"]})
with pd.ExcelWriter(sys.argv[2]) as xw:
    guide.to_excel(xw, sheet_name="说明", index=False)
    out.to_excel(xw, sheet_name="sample", index=False)
    summ.to_excel(xw, sheet_name="summary")
print(summ.to_string())
