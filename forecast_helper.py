import joblib
import numpy as np
import pandas as pd

bundle = joblib.load("aqi_forecast7.pkl")
models, feats, med = bundle["models"], bundle["feats"], bundle["median"]
recent = pd.read_csv("recent_aqi.csv", parse_dates=["Date"])


def aqi_bucket(x):
    if x <= 50: return "Good"
    if x <= 100: return "Satisfactory"
    if x <= 200: return "Moderate"
    if x <= 300: return "Poor"
    if x <= 400: return "Very Poor"
    return "Severe"


def forecast_7days(city):
    gi = recent[recent["City"] == city].set_index("Date").sort_index()
    if gi.empty:
        raise ValueError(f"No recent data for {city}")
    day = pd.Timedelta(days=1)
    last = gi["AQI"].dropna().index.max()
    a0 = gi.loc[last, "AQI"]
    a1 = gi["AQI"].get(last - day, np.nan)
    a6 = gi["AQI"].get(last - 6 * day, np.nan)
    win = gi["AQI"].loc[last - 6 * day: last]
    r7 = win.mean() if win.notna().sum() >= 4 else a0
    code = int(gi["city_code"].iloc[0])

    out = []
    for h in range(1, 8):
        t = last + h * day
        row = {"a0": a0, "a1": a1, "a6": a6, "r7": r7,
               "PM2.5_0": gi.loc[last, "PM2.5"], "PM10_0": gi.loc[last, "PM10"],
               "NO2_0": gi.loc[last, "NO2"], "CO_0": gi.loc[last, "CO"],
               "city_code": code, "tdow": t.dayofweek, "tmonth": t.month}
        X = pd.DataFrame([row])[feats].fillna(med[h])
        v = float(models[h].predict(X)[0])
        out.append({"day": h, "date": str(t.date()), "AQI": round(v),
                    "category": aqi_bucket(v)})
    return {"city": city, "based_on": str(last.date()), "forecast": out}


if __name__ == "__main__":
    for c in ["Bengaluru", "Delhi", "Brajrajnagar"]:
        r = forecast_7days(c)
        print(c, r["based_on"], [x["AQI"] for x in r["forecast"]])