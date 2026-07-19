import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request

from model import WEATHER_CATEGORIES, NUMERIC_FEATURES, FEATURE_COLUMNS

app = Flask(__name__)


with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)


def classify_traffic(volume: float) -> str:
  
    if volume < 1500:
        return 'Light'
    elif volume < 4000:
        return 'Moderate'
    else:
        return 'Heavy'


def build_feature_row(form) -> pd.DataFrame:

    # --- date / time ---
    dt = datetime.strptime(form['date_time'], '%Y-%m-%dT%H:%M')
    hour = dt.hour
    month = dt.month
    day = dt.day
    day_of_week = dt.weekday()
    is_weekend = int(day_of_week >= 5)

    # --- simple fields ---
    is_holiday = 1 if form.get('is_holiday') == 'on' else 0
    temp_celsius = float(form['temp'])
    temp_kelvin = temp_celsius + 273.15
    rain_1h = float(form.get('rain_1h') or 0)
    snow_1h = float(form.get('snow_1h') or 0)
    clouds_all = float(form.get('clouds_all') or 0)
    weather_main = form['weather_main']

    row = {
        'is_holiday': is_holiday,
        'temp': temp_kelvin,
        'rain_1h': rain_1h,
        'snow_1h': snow_1h,
        'clouds_all': clouds_all,
        'hour': hour,
        'month': month,
        'day': day,
        'day_of_week': day_of_week,
        'is_weekend': is_weekend,
    }
    for cat in WEATHER_CATEGORIES:
        row[f'weather_{cat}'] = 1 if weather_main == cat else 0

    df = pd.DataFrame([row])[FEATURE_COLUMNS]
    return df, {
        'date_time': dt.strftime('%A, %d %B %Y - %H:%M'),
        'temp': f"{temp_celsius:.1f}",
        'rain_1h': rain_1h,
        'snow_1h': snow_1h,
        'clouds_all': int(clouds_all),
        'weather_main': weather_main,
        'is_holiday': 'Yes' if is_holiday else 'No',
    }


@app.route('/')
def index():
    return render_template('index.html', weather_categories=WEATHER_CATEGORIES)


@app.route('/predict', methods=['POST'])
def predict():
    features, display_inputs = build_feature_row(request.form)

    features_scaled = features.copy()
    features_scaled[NUMERIC_FEATURES] = scaler.transform(features[NUMERIC_FEATURES])

    prediction = model.predict(features_scaled)[0]
    prediction = max(0, round(prediction))

    return render_template(
        'result.html',
        prediction=prediction,
        level=classify_traffic(prediction),
        inputs=display_inputs,
    )


if __name__ == '__main__':
    app.run(debug=True)