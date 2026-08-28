import pandas as pd
import numpy as np
import joblib

saved = joblib.load("models/freight_rate_model.joblib")
model = saved["model"]
weight_median = saved["weight_median"]
market_median = saved["market_median"]

def prepare(data, has_market_columns=True):
    data = data.copy()
    data["weight_clean"] = data["weight"].abs().fillna(weight_median)
    if has_market_columns:
        data["market_index_clean"] = data["market_index"].fillna(market_median)
    else:
        # december_chart_inputs.csv doesn't have these two columns at all
        data["market_index_clean"] = market_median
        data["quote_signal"] = 2.06  # training median

    data["date"] = pd.to_datetime(data["date"])
    day_of_year = data["date"].dt.dayofyear
    data["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    data["day_of_week"] = data["date"].dt.dayofweek
    data["equipment"] = data["equipment"].astype("category")
    return data

feature_columns = [
    "distance", "weight_clean", "market_index_clean", "quote_signal",
    "doy_sin", "doy_cos", "day_of_week", "equipment",
]

print("model and helper function loaded")

validation = pd.read_csv("data/validation.csv")
validation = prepare(validation, has_market_columns=True)

predicted_rate = np.exp(model.predict(validation[feature_columns]))

template = pd.read_csv("data/validation_predictions_template.csv")
result = template[["load_id"]].merge(
    pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": predicted_rate.round(2)}),
    on="load_id", how="left",
)
result.to_csv("validation_predictions.csv", index=False)
print("wrote validation_predictions.csv —", len(result), "rows")
print(result.head())


december = pd.read_csv("data/december_chart_inputs.csv")
december_ready = prepare(december, has_market_columns=False)

december["predicted_rate"] = np.exp(model.predict(december_ready[feature_columns])).round(2)
december.to_csv("data/december_chart_inputs.csv", index=False)
print(december[["date", "predicted_rate"]])