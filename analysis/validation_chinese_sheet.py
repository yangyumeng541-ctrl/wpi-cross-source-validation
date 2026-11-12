"""Chinese-language review sheet for the projection-validation sample (for the author's spot check)."""
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZH = {0: "MLCC结构与内电极", 1: "多层元件端电极与电镀", 2: "含铅PZT压电陶瓷与驱动器", 3: "微波介质陶瓷",
      4: "热敏/压敏电阻", 5: "导电浆料与分散剂", 6: "介电储能与弛豫铁电", 8: "钛酸钡基电容器介质",
      9: "介电陶瓷组合物（TDK）", 10: "叠层电容器介电组合物", 11: "无铅压电陶瓷", 12: "铌酸钾钠（KNN）压电",
      13: "玻璃陶瓷与LTCC介质", 14: "陶瓷封装与半导体模块", 15: "介电瓷微观结构", 16: "半导体陶瓷组合物",
      17: "离子导电及其他功能陶瓷", 18: "陶瓷介质滤波器与金属化", 19: "MLCC介电配方", 20: "介电瓷组合物（TDK）",
      21: "钛酸锶与BST介质", 22: "电线电缆用陶瓷绝缘"}
v = pd.read_excel(HERE / "outputs" / "revision" / "projection_validation.xlsx", sheet_name="sample")
t = v["assigned_topic"].str.extract(r"T(\d+)")[0].astype(int)
b = v["better_topic"].fillna("").str.extract(r"T(\d+)")[0]
judge = v["claude_prelabel"].map({"C": "对", "P": "差不多", "W": "错"})
reason = []
for c, tt, bb in zip(v["claude_prelabel"], t, b):
    if c == "C":
        reason.append(f"论文内容就是「{ZH[tt]}」，分得对")
    elif c == "P":
        reason.append(f"材料是同一类，但归到「{ZH[int(bb)]}」更合适" if bb == bb else "材料是同一类，但有更合适的主题")
    else:
        reason.append(f"应归到「{ZH[int(bb)]}」" if bb == bb else "论文讲的不是专利主题里的这类电子陶瓷（如超导、地聚物），分错了")
zh_titles = (HERE / "outputs" / "revision" / "validation_titles_zh.txt").read_text(encoding="utf-8").splitlines()
assert len(zh_titles) == len(v), (len(zh_titles), len(v))
out = pd.DataFrame({"序号": v["no"], "论文标题（中文）": zh_titles, "被分到的主题": [f"T{x} {ZH[x]}" for x in t],
                    "AI判断": judge, "AI理由": reason, "你的意见（看着明显不对就写“不同意”，其余留空）": "",
                    "英文原标题": v["title"]})
guide = pd.DataFrame({"怎么看这张表": [
    "每一行是一篇论文。程序把它自动分到了某个专利技术主题（第3列）。",
    "AI 逐篇判断这个分法对不对：对 = 分得正确；差不多 = 材料同类但有更合适的主题；错 = 分错了。",
    "你不需要懂材料：只看第3列主题和第5列理由，标题里明显不相干的（比如标题讲超导，却被分到电容器）再看一眼。",
    "觉得明显不对的，在最后一列写“不同意”；其余留空即表示认可。",
    "统计：220 篇中 对 143、差不多 65、错 12。"]})
with pd.ExcelWriter(HERE / "映射验证_中文核查表.xlsx") as xw:
    guide.to_excel(xw, sheet_name="说明", index=False)
    out.to_excel(xw, sheet_name="核查表", index=False)
print(judge.value_counts().to_dict())
