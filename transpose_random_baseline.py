import pandas as pd

df = pd.read_csv("random-baseline-summary.csv").set_index("case")

cases = ["case39", "case39s", "case68", "case68s"]
rows = [
    ("n", "n", "int"),
    ("F0", "F0", "sci"),
    ("F1 (rank)", "F1_top_simulation", "sci"),
    ("F1 (mean)", "F1_random_mean", "sci"),
    ("F1 (min)", "F1_random_min", "sci"),
    ("F1 (max)", "F1_random_max", "sci"),
]

lines = ["metric," + ",".join(cases)]
for label, col, kind in rows:
    vals = []
    for c in cases:
        v = df.loc[c, col]
        vals.append(str(int(v)) if kind == "int" else f"{v:.3e}")
    lines.append(label + "," + ",".join(vals))

with open("random-baseline-summary-transposed.csv", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
