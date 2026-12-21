import os
import time
import requests
from flask import Flask, render_template, render_template_string, request, jsonify
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

app = Flask(__name__)

# ---------------------------------------------------------------
# Models and data
# All model and CSV files must be in the same folder as app.py
# ---------------------------------------------------------------

# CHANGED: 7 features, no O3 (live ozone from the API does not match
# the ground-sensor ozone the training data had)
LIVE_FEATS = ["PM2.5", "PM10", "NO", "NO2", "NH3", "CO", "SO2"]

# CHANGED: v2 model
model = joblib.load("aqi_live_model_v2.pkl")
city_data = pd.read_csv("city_latest_values.csv", index_col="City")[LIVE_FEATS]

F7 = joblib.load("aqi_forecast7.pkl")
F7_MODELS = F7["models"]
F7_FEATS = F7["feats"]
F7_MEDIAN = F7["median"]

recent = pd.read_csv("recent_aqi.csv", parse_dates=["Date"])
horizon_df = pd.read_csv("forecast_horizon_results.csv")

seasonal_df = pd.read_csv("seasonal_aqi.csv")
seasonal_info_df = pd.read_csv("seasonal_model_info.csv")

comparison_df = pd.read_csv("model_comparison.csv")
importance_df = pd.read_csv("feature_importance.csv")

# OpenWeatherMap key comes from an environment variable, never from the code
OWM_KEY = os.environ.get("OWM_KEY")
OWM = "https://api.openweathermap.org"


# CHANGED: numbers for the 7-feature model
MODEL_INFO = {
    "Model Used": "Random Forest (tuned)",
    "Number of Trees": 100,
    "R² Score": 0.899,
    "RMSE": 43.02,
    "MAE": 22.37
}

BUCKETS = [
    "Good", "Satisfactory", "Moderate",
    "Poor", "Very Poor", "Severe"
]

BUCKET_COLORS = {
    "Good": "#4caf50",
    "Satisfactory": "#8bc34a",
    "Moderate": "#ffc107",
    "Poor": "#ff9800",
    "Very Poor": "#d9382b",
    "Severe": "#9c27b0"
}


# ---------------------------------------------------------------
# AQI category
# ---------------------------------------------------------------

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good", "#4caf50", "0-50"
    elif aqi <= 100:
        return "Satisfactory", "#8bc34a", "51-100"
    elif aqi <= 200:
        return "Moderate", "#ffc107", "101-200"
    elif aqi <= 300:
        return "Poor", "#ff9800", "201-300"
    elif aqi <= 400:
        return "Very Poor", "#d9382b", "301-400"
    else:
        return "Severe", "#9c27b0", "401+"


# ---------------------------------------------------------------
# Health advice
# ---------------------------------------------------------------

HEALTH_ADVICE = {
    "Good": {
        "summary": "Air quality is good and safe for everyone.",
        "risk": "Minimal impact on health.",
        "tips": [
            "Enjoy outdoor activities as usual",
            "Good time to open windows for fresh air"
        ]
    },
    "Satisfactory": {
        "summary": "Air quality is acceptable for most people.",
        "risk": "Very sensitive people may feel minor breathing discomfort.",
        "tips": [
            "Outdoor activities are fine for most people",
            "Sensitive people should watch for symptoms"
        ]
    },
    "Moderate": {
        "summary": "Air quality is moderately polluted.",
        "risk": "Sensitive groups may experience discomfort.",
        "tips": [
            "Reduce prolonged or heavy outdoor exercise if sensitive",
            "Follow your prescribed medication plan"
        ]
    },
    "Poor": {
        "summary": "Air quality is poor.",
        "risk": "Prolonged exposure may cause breathing discomfort.",
        "tips": [
            "Avoid long outdoor activity",
            "Sensitive groups should stay indoors",
            "Consider wearing a mask outside"
        ]
    },
    "Very Poor": {
        "summary": "Air quality is very poor.",
        "risk": "Prolonged exposure can cause respiratory illness.",
        "tips": [
            "Avoid outdoor activity",
            "Wear an N95 mask if you must go out",
            "Keep windows closed"
        ]
    },
    "Severe": {
        "summary": "Air quality is severe.",
        "risk": "Air pollution can seriously affect health.",
        "tips": [
            "Stay indoors and avoid outdoor exertion",
            "Keep windows closed",
            "Wear an N95 mask if going out is unavoidable"
        ]
    }
}


FEATURE_IMPORTANCES = dict(
    zip(city_data.columns, model.feature_importances_)
)


def get_main_pollutant(row):
    contributions = {
        p: row[p] * FEATURE_IMPORTANCES[p]
        for p in row.index
    }
    return max(contributions, key=contributions.get)


# ---------------------------------------------------------------
# Pollutant names and units
# ---------------------------------------------------------------

POLLUTANTS = {
    "PM2.5": {
        "label": "Fine particles (PM2.5)",
        "unit": "µg/m³",
        "group": "Particulate matter"
    },
    "PM10": {
        "label": "Coarse particles (PM10)",
        "unit": "µg/m³",
        "group": "Particulate matter"
    },
    "NO": {
        "label": "Nitric oxide (NO)",
        "unit": "µg/m³",
        "group": "Nitrogen compounds"
    },
    "NO2": {
        "label": "Nitrogen dioxide (NO2)",
        "unit": "µg/m³",
        "group": "Nitrogen compounds"
    },
    "NOx": {
        "label": "Nitrogen oxides (NOx)",
        "unit": "µg/m³",
        "group": "Nitrogen compounds"
    },
    "NH3": {
        "label": "Ammonia (NH3)",
        "unit": "µg/m³",
        "group": "Nitrogen compounds"
    },
    "CO": {
        "label": "Carbon monoxide (CO)",
        "unit": "mg/m³",
        "group": "Other gases"
    },
    "SO2": {
        "label": "Sulphur dioxide (SO2)",
        "unit": "µg/m³",
        "group": "Other gases"
    },
    "O3": {
        "label": "Ozone (O3)",
        "unit": "µg/m³",
        "group": "Other gases"
    },
    "Benzene": {
        "label": "Benzene",
        "unit": "µg/m³",
        "group": "Organic compounds"
    },
    "Toluene": {
        "label": "Toluene",
        "unit": "µg/m³",
        "group": "Organic compounds"
    }
}

UNITS = {k: v["unit"] for k, v in POLLUTANTS.items()}


# ---------------------------------------------------------------
# AQI scale position
# ---------------------------------------------------------------

def scale_position(aqi):
    edges = [0, 50, 100, 200, 300, 400, 500]
    a = max(0.0, min(float(aqi), 500.0))

    for i in range(6):
        lo, hi = edges[i], edges[i + 1]

        if a <= hi:
            return round(
                (i + (a - lo) / (hi - lo)) / 6 * 100,
                1
            )

    return 100.0


# ---------------------------------------------------------------
# Live AQI (OpenWeatherMap, last 24 hours averaged)
# ---------------------------------------------------------------

def live_aqi(place):
    if not OWM_KEY:
        return {"error": "Live data is not configured on the server."}

    try:
        geo = requests.get(
            f"{OWM}/geo/1.0/direct",
            params={"q": f"{place},IN", "limit": 1, "appid": OWM_KEY},
            timeout=10
        ).json()

        if not isinstance(geo, list) or len(geo) == 0:
            return {"error": "Could not find that place in India."}

        lat, lon = geo[0]["lat"], geo[0]["lon"]

        end = int(time.time())
        hist = requests.get(
            f"{OWM}/data/2.5/air_pollution/history",
            params={
                "lat": lat,
                "lon": lon,
                "start": end - 24 * 3600,
                "end": end,
                "appid": OWM_KEY
            },
            timeout=10
        ).json()

        rows = [x["components"] for x in hist.get("list", [])]

        if len(rows) < 12:
            return {"error": "Not enough recent data for this place."}

    except Exception:
        return {"error": "The live data service did not respond. Try again."}

    avg = pd.DataFrame(rows).mean()

    # CHANGED: no O3 here
    X = pd.DataFrame([{
        "PM2.5": avg["pm2_5"],
        "PM10": avg["pm10"],
        "NO": avg["no"],
        "NO2": avg["no2"],
        "NH3": avg["nh3"],
        "CO": avg["co"] / 1000,   # µg/m³ -> mg/m³ (dataset unit)
        "SO2": avg["so2"],
    }], columns=LIVE_FEATS)

    aqi = round(float(model.predict(X)[0]), 1)
    category, color, aqi_range = get_aqi_category(aqi)

    return {
        "place": geo[0]["name"],
        "state": geo[0].get("state", ""),
        "aqi": aqi,
        "category": category,
        "color": color,
        "range": aqi_range,
        "hours_used": len(rows),
        "pollutants": {
            k: round(float(v), 2) for k, v in X.iloc[0].items()
        },
    }


# ---------------------------------------------------------------
# Similar Cities
# ---------------------------------------------------------------

scaler = StandardScaler()

scaled_data = scaler.fit_transform(city_data)

scaled_df = pd.DataFrame(
    scaled_data,
    index=city_data.index,
    columns=city_data.columns
)

knn = NearestNeighbors(
    n_neighbors=5,
    metric="euclidean"
)

knn.fit(scaled_df)


def get_similar_cities(city, top_n=4):
    distances, indices = knn.kneighbors(
        [scaled_df.loc[city]],
        n_neighbors=top_n + 1
    )

    result_cities = city_data.index[indices[0]]

    dist_series = pd.Series(
        distances[0],
        index=result_cities
    ).drop(city)

    return dist_series.sort_values().head(top_n)


def build_similar_result(city):
    similar_series = get_similar_cities(city)
    results = []

    for other_city, dist in similar_series.items():
        row = city_data.loc[other_city]

        pred = round(
            float(model.predict(row.values.reshape(1, -1))[0]),
            2
        )

        category, color, _ = get_aqi_category(pred)
        match_pct = round(max(0, 100 - dist * 10), 1)

        results.append({
            "city": other_city,
            "aqi": pred,
            "category": category,
            "color": color,
            "match": match_pct
        })

    own_row = city_data.loc[city]

    own_pred = round(
        float(model.predict(own_row.values.reshape(1, -1))[0]),
        2
    )

    own_category, own_color, _ = get_aqi_category(own_pred)

    comparison_cities = [city] + [
        r["city"] for r in results
    ]

    comparison_table = []

    for pollutant in city_data.columns:
        comparison_table.append({
            "pollutant": pollutant,
            "vals": [
                round(float(city_data.loc[c, pollutant]), 2)
                for c in comparison_cities
            ]
        })

    return {
        "selected_city": city,
        "own_prediction": own_pred,
        "own_category": own_category,
        "own_color": own_color,
        "results": results,
        "pollutant_names": list(city_data.columns),
        "comparison_cities": comparison_cities,
        "comparison_table": comparison_table
    }


# ---------------------------------------------------------------
# Dashboard section 1: Predict AQI
# ---------------------------------------------------------------

def predict_section(city):
    row = city_data.loc[city]

    X = pd.DataFrame(
        [row.to_dict()],
        columns=city_data.columns
    )

    aqi = round(float(model.predict(X)[0]), 1)

    category, color, aqi_range = get_aqi_category(aqi)

    max_val = float(row.max()) or 1.0

    pollutants = [
        {
            "name": k,
            "label": POLLUTANTS[k]["label"],
            "unit": POLLUTANTS[k]["unit"],
            "value": round(float(v), 1),
            "pct": round(float(v) / max_val * 100, 1)
        }
        for k, v in row.items()
    ]

    return {
        "aqi": aqi,
        "category": category,
        "color": color,
        "aqi_range": aqi_range,
        "marker": scale_position(aqi),
        "pollutants": pollutants,
        "main": get_main_pollutant(row),
        "advice": HEALTH_ADVICE[category]
    }


# ---------------------------------------------------------------
# Dashboard section 2: Seven-day AQI forecast
# ---------------------------------------------------------------

def forecast_7days(city):
    gi = (
        recent[recent["City"] == city]
        .set_index("Date")
        .sort_index()
    )

    valid = gi["AQI"].dropna()

    if valid.empty:
        return None

    last = valid.index.max()
    day = pd.Timedelta(days=1)

    a0 = gi.loc[last, "AQI"]
    a1 = gi["AQI"].get(last - day, np.nan)
    a6 = gi["AQI"].get(last - 6 * day, np.nan)

    win = gi["AQI"].loc[last - 6 * day:last]

    r7 = (
        win.mean()
        if win.notna().sum() >= 4
        else a0
    )

    days = []

    for h in range(1, 8):
        t = last + h * day

        row = {
            "a0": a0,
            "a1": a1,
            "a6": a6,
            "r7": r7,
            "PM2.5_0": gi.loc[last, "PM2.5"],
            "PM10_0": gi.loc[last, "PM10"],
            "NO2_0": gi.loc[last, "NO2"],
            "CO_0": gi.loc[last, "CO"],
            "city_code": gi["city_code"].iloc[0],
            "tdow": t.dayofweek,
            "tmonth": t.month
        }

        X = pd.DataFrame([row])[F7_FEATS]

        X = X.fillna(F7_MEDIAN[h])

        v = float(F7_MODELS[h].predict(X)[0])

        category, color, _ = get_aqi_category(v)

        days.append({
            "day": h,
            "label": t.strftime("%a %d %b"),
            "aqi": int(round(v)),
            "category": category,
            "color": color
        })

    past = [
        {
            "label": d.strftime("%d %b"),
            "aqi": int(round(a))
        }
        for d, a in valid.tail(7).items()
    ]

    top = max(
        [p["aqi"] for p in past]
        + [d["aqi"] for d in days]
    ) or 1

    chart = []

    for p in past:
        chart.append({
            "label": p["label"],
            "aqi": p["aqi"],
            "kind": "past",
            "color": "#9aa8b5",
            "h": round(p["aqi"] / top * 100, 1)
        })

    for d in days:
        chart.append({
            "label": d["label"].split(" ", 1)[1],
            "aqi": d["aqi"],
            "kind": "future",
            "color": d["color"],
            "h": round(d["aqi"] / top * 100, 1)
        })

    return {
        "based_on": last.strftime("%d %b %Y"),
        "days": days,
        "chart": chart,
        "n_past": len(past),
        "top": top
    }


def horizon_table():
    rows = []

    for _, r in horizon_df.iterrows():
        rows.append({
            "day": int(r["Day"]),
            "naive_mae": round(r["Naive MAE"], 1),
            "rf_mae": round(r["RF MAE"], 1),
            "naive_r2": round(r["Naive R2"], 3),
            "rf_r2": round(r["RF R2"], 3)
        })

    return rows


# ---------------------------------------------------------------
# Dashboard section 3: Seasonal AQI
# ---------------------------------------------------------------

MONTH_FULL = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

SEASONAL_CITIES = set(seasonal_df["City"])


def seasonal_section(city):
    t = (
        seasonal_df[seasonal_df["City"] == city]
        .sort_values("Month")
    )

    if len(t) < 12:
        return None

    top = max(
        float(t["Avg_AQI"].max()),
        float(t["P75"].max())
    ) or 1.0

    months = []

    for r in t.itertuples():
        cat, color, rng = get_aqi_category(
            float(r.Avg_AQI)
        )

        months.append({
            "n": int(r.Month),
            "short": r.MonthName,
            "full": MONTH_FULL[int(r.Month) - 1],
            "avg": int(round(r.Avg_AQI)),
            "low": int(round(r.P25)),
            "high": int(round(r.P75)),
            "days": int(r.Days),
            "years": int(r.Years),
            "category": cat,
            "color": color,
            "range": rng,
            "h": round(float(r.Avg_AQI) / top * 100, 1),
            "h_low": round(float(r.P25) / top * 100, 1),
            "h_high": round(float(r.P75) / top * 100, 1),
            "advice": HEALTH_ADVICE[cat]
        })

    best = min(months, key=lambda m: m["avg"])
    worst = max(months, key=lambda m: m["avg"])

    careful = [
        m["short"] for m in months
        if m["avg"] > 200
    ]

    headline = (
        f"In {city}, the air is usually cleanest in "
        f"{best['full']} (about {best['avg']}) "
        f"and worst in {worst['full']} "
        f"(about {worst['avg']})."
    )

    note = None

    if min(m["avg"] for m in months) > 200:
        note = (
            "Readings for this city in the dataset are very "
            "high in every month, so compare its months "
            "with each other rather than with other cities."
        )

    return {
        "months": months,
        "best": best,
        "worst": worst,
        "careful": careful,
        "headline": headline,
        "note": note,
        "swing": worst["avg"] - best["avg"]
    }


def seasonal_all():
    rows = []

    for city, t in seasonal_df.groupby("City"):
        if len(t) < 12:
            continue

        best = t.loc[t["Avg_AQI"].idxmin()]
        worst = t.loc[t["Avg_AQI"].idxmax()]

        cat, color, _ = get_aqi_category(
            float(worst["Avg_AQI"])
        )

        rows.append({
            "city": city,
            "best_month": best["MonthName"],
            "best_aqi": int(round(best["Avg_AQI"])),
            "worst_month": worst["MonthName"],
            "worst_aqi": int(round(worst["Avg_AQI"])),
            "color": color
        })

    rows.sort(
        key=lambda r: r["worst_aqi"],
        reverse=True
    )

    worst_counts = pd.Series(
        [r["worst_month"] for r in rows]
    ).value_counts()

    summary = {
        "total": len(rows),
        "skipped": max(0, len(city_data) - len(rows)),
        "common_worst": (
            worst_counts.index[0]
            if len(worst_counts) else ""
        ),
        "common_worst_n": (
            int(worst_counts.iloc[0])
            if len(worst_counts) else 0
        )
    }

    return rows, summary


def seasonal_model():
    out = {
        "rf_r2": None,
        "avg_r2": None,
        "rf_mae": None,
        "avg_mae": None,
        "pct": None,
        "trained": "",
        "tested": ""
    }

    for _, r in seasonal_info_df.iterrows():
        if str(r["Method"]).startswith(
            "Seasonal Random Forest"
        ):
            out["rf_r2"] = float(r["R2"])
            out["rf_mae"] = float(r["MAE"])

        elif str(r["Method"]).startswith(
            "Monthly average"
        ):
            out["avg_r2"] = float(r["R2"])
            out["avg_mae"] = float(r["MAE"])

        out["trained"] = str(r["Trained_on"])
        out["tested"] = str(r["Tested_on"])

    scores = [
        v for v in (out["rf_r2"], out["avg_r2"])
        if v is not None
    ]

    out["pct"] = (
        int(round(max(scores) * 100))
        if scores else None
    )

    return out


# ---------------------------------------------------------------
# Dashboard section 4: Model comparison
# ---------------------------------------------------------------

def models_section():
    rows = []

    ordered = comparison_df.sort_values(
        ["R2", "MAE"],
        ascending=[False, True]
    )

    best_model = ordered.iloc[0]["Model"]

    for _, r in ordered.iterrows():
        rows.append({
            "model": r["Model"],
            "r2": float(r["R2"]),
            "mae": float(r["MAE"]),
            "rmse": float(r["RMSE"]),
            "cv": float(r["CV_R2"]),
            "cv_std": float(r["CV_std"]),
            "w": round(float(r["R2"]) * 100, 1),
            "best": bool(r["Model"] == best_model)
        })

    imp = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    top_imp = float(imp["Importance"].max()) or 1

    features = [
        {
            "name": r["Pollutant"],
            "value": round(float(r["Importance"]), 4),
            "pct": round(
                float(r["Importance"]) / top_imp * 100,
                1
            )
        }
        for _, r in imp.iterrows()
    ]

    top2 = round(
        float(imp["Importance"].head(2).sum()) * 100
    )

    return {
        "rows": rows,
        "features": features,
        "top2_names": list(imp["Pollutant"].head(2)),
        "top2_pct": top2
    }


# ---------------------------------------------------------------
# Routes
# ---------------------------------------------------------------

DATA_END = recent["Date"].max().strftime("%d %b %Y")


@app.route("/")
def landing():
    return render_template(
        "landing.html",
        model_rows=len(comparison_df)
    )


@app.route("/dashboard")
def dashboard():
    cities = city_data.index.tolist()

    city = request.args.get("city")

    if city not in city_data.index:
        city = (
            "Delhi"
            if "Delhi" in city_data.index
            else cities[0]
        )

    se_all, se_summary = seasonal_all()

    return render_template(
        "dashboard.html",
        cities=cities,
        selected_city=city,
        pred=predict_section(city),
        model_info=MODEL_INFO,
        data_end=DATA_END,
        fc=(
            forecast_7days(city)
            if city in set(recent["City"])
            else None
        ),
        horizon=horizon_table(),
        se=seasonal_section(city),
        se_all=se_all,
        se_summary=se_summary,
        se_model=seasonal_model(),
        mods=models_section()
    )


@app.route("/similar", methods=["GET", "POST"])
def similar():
    cities = city_data.index.tolist()

    city = None

    asked = (
        request.form.get("city")
        if request.method == "POST"
        else request.args.get("city")
    )

    if asked in city_data.index:
        city = asked

    if city:
        return render_template(
            "similar.html",
            cities=cities,
            units=UNITS,
            **build_similar_result(city)
        )

    return render_template(
        "similar.html",
        cities=cities,
        units=UNITS
    )


# Live AQI for any place in India (JSON)
@app.route("/api/live")
def api_live():
    place = request.args.get("place", "").strip()

    if not place:
        return jsonify({"error": "Type a place name."}), 400

    return jsonify(live_aqi(place))


# Live AQI page
@app.route("/live")
def live_page():
       return render_template("live.html", active="live")


# ---------------------------------------------------------------
# Friendly error pages
# ---------------------------------------------------------------

ERROR_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
content="width=device-width, initial-scale=1">
<title>{{ title }}</title>

<style>
body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #F4F7F5;
    font-family: 'Segoe UI', system-ui, Arial, sans-serif;
    color: #20312B;
}

.box {
    background: #fff;
    border: 1px solid #E0E8E2;
    border-radius: 14px;
    padding: 32px;
    max-width: 420px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(32,49,43,.06);
}

h1 {
    margin: 0 0 8px;
    font-size: 22px;
}

p {
    margin: 0 0 20px;
    color: #66756D;
    line-height: 1.6;
}

a {
    display: inline-block;
    background: #176B60;
    color: #fff;
    text-decoration: none;
    padding: 10px 20px;
    border-radius: 10px;
    font-weight: 600;
}
</style>
</head>

<body>
<div class="box">
    <h1>{{ title }}</h1>
    <p>{{ message }}</p>
    <a href="/dashboard">Back to dashboard</a>
</div>
</body>
</html>
"""


@app.errorhandler(404)
def not_found(e):
    return render_template_string(
        ERROR_PAGE,
        title="Page not found",
        message=(
            "That page does not exist. "
            "Use the dashboard to explore the data."
        )
    ), 404


@app.errorhandler(500)
def server_error(e):
    return render_template_string(
        ERROR_PAGE,
        title="Something went wrong",
        message=(
            "The page could not be loaded. "
            "Please go back and try again."
        )
    ), 500


# ---------------------------------------------------------------
# Run application
# ---------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)