# AQI Predictor

A web app that estimates and analyses air quality (AQI) for Indian cities, built with Flask and scikit-learn. It started as a Random Forest model that predicts AQI from pollutant levels, and was extended with forecasting, seasonal analysis, model comparison and a live AQI estimate for any city or town in India.

**Live demo:** https://aqi-predictor-f6he.onrender.com
(Hosted on a free plan, so the first visit after a quiet period can take about a minute to wake up.)

## Features

| Feature | What it does | Data |
|---|---|---|
| **Live AQI** | Type any place in India and get an estimated AQI from the last 24 hours of pollution data | OpenWeatherMap API (live) |
| **Predict AQI** | AQI for a city from its latest recorded pollutant values | Historical (2015 to mid 2020) |
| **7-Day Forecast** | Forecasts AQI for the next 7 days using one model per day, compared against a naive baseline | Historical |
| **Seasonal AQI** | Best and worst months for each city, with a seasonal model | Historical |
| **Model Comparison** | Several regression models compared with cross-validation, plus feature importance | Historical |
| **Similar Cities** | Finds cities with similar pollution profiles using K-Nearest Neighbours | Historical |

## How the live estimate works

1. The place name is converted to coordinates (OpenWeatherMap Geocoding API).
2. The last 24 hours of pollutant readings for that location are fetched and averaged, in line with how CPCB averages over 24 hours.
3. Units are matched to the training data (for example CO from µg/m³ to mg/m³).
4. A Random Forest trained on 7 pollutants (PM2.5, PM10, NO, NO2, NH3, CO, SO2) predicts the AQI on the Indian scale.

Model scores on held-out historical data: R² 0.899, MAE 22.4, RMSE 43.0.

## Limitations

- The live value is an **estimate**. It comes from modelled pollution data for an area, while the training data came from ground stations.
- In spot checks against the CPCB website on four cities, the estimate differed by about 1 to 61 AQI points, so it should be used as a rough guide, not for health decisions.
- Ozone was left out of the live model on purpose: the API's ozone values did not match the station ozone in the training data and pushed estimates too high in clean areas.
- The other dashboard sections use historical data only (2015 to mid 2020) and are not live.

## Tech stack

Python, Flask, scikit-learn, pandas, NumPy, OpenWeatherMap API, deployed on Render.

## Data

Kaggle "Air Quality Data in India" dataset (CPCB data, 26 cities, 2015 to 2020).

## Run locally

```
pip install -r requirements.txt
set OWM_KEY=your_openweathermap_key     (Windows, Command Prompt)
python app.py
```

Then open http://127.0.0.1:5000

The OpenWeatherMap key is read from the `OWM_KEY` environment variable and is not stored in the code.