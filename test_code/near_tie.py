import pandas as pd

df = pd.read_csv("logs/misclassification/<folder>/predictions.csv")
fr = df[[c for c in df.columns if c.endswith("_fraction")]].to_numpy()
fr.sort(axis=1)
margin = fr[:, -1] - fr[:, -2]
print("Share of near ties (margin < 0.05):", (margin < 0.05).mean())
