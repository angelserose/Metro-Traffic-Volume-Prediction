import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

RANDOM_STATE = 42

WEATHER_CATEGORIES = [
    'Clear', 'Clouds', 'Drizzle', 'Fog', 'Haze', 'Mist',
    'Rain', 'Smoke', 'Snow', 'Squall', 'Thunderstorm'
]

NUMERIC_FEATURES = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'hour', 'month', 'day', 'day_of_week'
]

FEATURE_COLUMNS = (
    ['is_holiday'] + NUMERIC_FEATURES + ['is_weekend']
    + [f'weather_{w}' for w in WEATHER_CATEGORIES]
)


def load_data(path='data/Metro_Interstate_Traffic_Volume.csv'):
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning + feature engineering pipeline."""
    df = df.copy()

    # ---------- 1. Remove exact duplicate rows ----------
    df = df.drop_duplicates()

    # ---------- 2. Handle the 'holiday' column ----------
    # pandas reads the literal string "None" as NaN -> real "no holiday" rows
    df['holiday'] = df['holiday'].fillna('None')
    df['is_holiday'] = (df['holiday'] != 'None').astype(int)

    # ---------- 3. Fix corrupted 'temp' values ----------
    
    df.loc[df['temp'] <= 100, 'temp'] = np.nan
    df['temp'] = df['temp'].fillna(df['temp'].median())

    # ---------- 4. Fix the known 'rain_1h' data-entry error ----------
    
    rain_cap = df['rain_1h'].quantile(0.995)
    df.loc[df['rain_1h'] > rain_cap, 'rain_1h'] = rain_cap

    # ---------- 5. snow_1h / clouds_all ----------


    # ---------- 6. Date-time feature engineering ----------
    df['date_time'] = pd.to_datetime(df['date_time'])
    df['hour'] = df['date_time'].dt.hour
    df['month'] = df['date_time'].dt.month
    df['day'] = df['date_time'].dt.day
    df['day_of_week'] = df['date_time'].dt.dayofweek  # 0=Mon ... 6=Sun
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # ---------- 7. Encode weather_main (one-hot, fixed category list) ----------
    for cat in WEATHER_CATEGORIES:
        df[f'weather_{cat}'] = (df['weather_main'] == cat).astype(int)

    # ---------- 8. Drop columns we no longer need ----------
    df = df.drop(columns=['holiday', 'weather_main', 'weather_description', 'date_time'])

    # ---------- 9. Final missing-value safety net ----------
    df = df.dropna()

    return df


def build_train_test(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df['traffic_volume']
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def train_and_select_best(X_train, X_test, y_train, y_test, scaler):
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[NUMERIC_FEATURES] = scaler.transform(X_train[NUMERIC_FEATURES])
    X_test_scaled[NUMERIC_FEATURES] = scaler.transform(X_test[NUMERIC_FEATURES])

    candidates = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Decision Tree': DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=15),
        'Random Forest': RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }

    results = []
    fitted_models = {}

    for name, model in candidates.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        results.append({'Model': name, 'R2': r2, 'MAE': mae, 'RMSE': rmse})
        fitted_models[name] = model
        print(f"{name:22s} | R2: {r2:.4f} | MAE: {mae:8.2f} | RMSE: {rmse:8.2f}")

    results_df = pd.DataFrame(results).sort_values('R2', ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]['Model']
    best_model = fitted_models[best_name]

    print("\n=== Model comparison (sorted by R2) ===")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")

    return best_model, best_name, results_df


def main():
    print("Loading data...")
    raw = load_data()

    print("Preprocessing data...")
    df = preprocess(raw)
    print(f"Clean dataset shape: {df.shape}")

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = build_train_test(df)

    print("Fitting scaler on numeric features...")
    scaler = StandardScaler()
    scaler.fit(X_train[NUMERIC_FEATURES])

    print("Training candidate models...\n")
    best_model, best_name, results_df = train_and_select_best(
        X_train, X_test, y_train, y_test, scaler
    )

    with open('model.pkl', 'wb') as f:
        pickle.dump(best_model, f)

    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    results_df.to_csv('model_comparison_results.csv', index=False)

    print(f"\nSaved best model ('{best_name}') to model.pkl")
    print("Saved fitted scaler to scaler.pkl")


if __name__ == '__main__':
    main()