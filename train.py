import pandas as pd
import numpy as np

df = pd.read_csv("data/train_test.csv")

# fix the sign-flip bug: make every weight positive
df["weight_clean"] = df["weight"].abs()

# fill missing weight with the typical (median) weight
weight_median = df["weight_clean"].median()
df["weight_clean"] = df["weight_clean"].fillna(weight_median)

# same idea for market_index
market_median = df["market_index"].median()
df["market_index_clean"] = df["market_index"].fillna(market_median)

print("remaining missing values:")
print(df[["weight_clean", "market_index_clean"]].isna().sum())


df["date"] = pd.to_datetime(df["date"])
day_of_year = df["date"].dt.dayofyear

df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
df["day_of_week"] = df["date"].dt.dayofweek

df["equipment"] = df["equipment"].astype("category")

feature_columns = [
    "distance", "weight_clean", "market_index_clean", "quote_signal",
    "doy_sin", "doy_cos", "day_of_week", "equipment",
]

print(df[feature_columns].head())

cutoff = df["date"].quantile(0.8)

train_rows = df[df["date"] <= cutoff]
holdout_rows = df[df["date"] > cutoff]

print("cutoff date:", cutoff)
print("training on:", len(train_rows), "rows")
print("holding out:", len(holdout_rows), "rows")

from sklearn.ensemble import HistGradientBoostingRegressor

X_train = train_rows[feature_columns]
y_train = np.log(train_rows["posted_rate"])

model = HistGradientBoostingRegressor(
    categorical_features=["equipment"],
    max_iter=500,
    learning_rate=0.05,
    random_state=42,
)
model.fit(X_train, y_train)

print("model trained")


from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

X_holdout = holdout_rows[feature_columns]
y_holdout_actual = holdout_rows["posted_rate"]

predicted_log = model.predict(X_holdout)
predicted = np.exp(predicted_log)

mae = mean_absolute_error(y_holdout_actual, predicted)
mape = mean_absolute_percentage_error(y_holdout_actual, predicted)

print(f"MAE:  ${mae:.2f}")
print(f"MAPE: {mape * 100:.2f}%")


import joblib

X_full = df[feature_columns]
y_full = np.log(df["posted_rate"])

final_model = HistGradientBoostingRegressor(
    categorical_features=["equipment"],
    max_iter=500,
    learning_rate=0.05,
    random_state=42,
)
final_model.fit(X_full, y_full)

joblib.dump(
    {"model": final_model, "weight_median": weight_median, "market_median": market_median},
    "models/freight_rate_model.joblib",
)
print("saved model to models/freight_rate_model.joblib")