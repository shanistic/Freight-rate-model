import pandas as pd

df = pd.read_csv("data/train_test.csv")
print(df.head())

print("rows, columns:", df.shape)
print("columns:", df.columns.tolist())
print(df.dtypes)


print(df.isna().sum())
print(df.describe())

print(df["weight"].describe())

negative_weights = df[df["weight"] < 0]
print("negative weight rows:", len(negative_weights))
print(negative_weights["weight"].describe())

print("duplicate rows:", df.duplicated().sum())
print("duplicate load_id:", df["load_id"].duplicated().sum())

cols = ["distance", "weight", "market_index", "quote_signal", "posted_rate"]
print(df[cols].corr()["posted_rate"])

df["rate_per_mile"] = df["posted_rate"] / df["distance"]
print(df.groupby("equipment")["rate_per_mile"].mean())



val = pd.read_csv("data/validation.csv")

print("train dates:", df["date"].min(), "to", df["date"].max())
print("val dates:", val["date"].min(), "to", val["date"].max())

train_cities = set(df["pickup"]) | set(df["delivery"])
val_cities = set(val["pickup"]) | set(val["delivery"])
print("cities in validation never seen in training:", val_cities - train_cities)