# =====================================================
# COMBINED MODEL: PREDICT TEMPERATURE & WEATHER 6 HOURS AHEAD
# INPUT:  6 FEATURES (current time): temperature, humidity, pressure, wind_speed, wind_gust, cloudcover
# OUTPUT: 
#   - Temperature 6 hours later (SVR - LinearSVR)
#   - Weather class 6 hours later (KNN)
# =====================================================

import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.svm import LinearSVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


# =====================================================
# 1. LOAD DATA
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "Datasets" / "weather_data_final_cleaned.csv"

df = pd.read_csv(data_path)

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
df = df.set_index("time")

print(f"Loaded {len(df)} rows (continuous hourly data)")
print(f"Weather classes: {df['weather_main'].unique()}")


# =====================================================
# 2. CREATE TARGETS AND LAG FEATURES
# =====================================================

# Target for regression: temperature 6 hours ahead
df["temp_t_plus_6"] = df["temperature"].shift(-6)

# Target for classification: weather 6 hours ahead
df["weather_6h_ahead"] = df["weather_main"].shift(-6)

# Feature: previous temperature (lag 1 hour)
df["temp_lag1"] = df["temperature"].shift(1)

# Drop rows with NaN
df = df.dropna(subset=["temp_t_plus_6", "weather_6h_ahead", "temp_lag1"])

print(f"Usable rows after dropna: {len(df)}")


# =====================================================
# 3. DEFINE FEATURES & TARGETS
# =====================================================

# SVR features (6 features including temp_lag1)
svr_features = ["temp_lag1", "humidity", "pressure", "wind_gust", "wind_speed", "cloudcover"]

# KNN features (6 features including temperature, wind_direction)
knn_features = ["temperature", "humidity", "pressure", "wind_speed", "wind_direction", "cloudcover"]

X_svr = df[svr_features]
y_svr = df["temp_t_plus_6"]

X_knn = df[knn_features]
y_knn = df["weather_6h_ahead"]


# =====================================================
# 4. ENCODE LABELS FOR CLASSIFICATION
# =====================================================

label_encoder = LabelEncoder()
y_knn_encoded = label_encoder.fit_transform(y_knn)

print(f"Weather classes: {label_encoder.classes_}")


# =====================================================
# 5. CHRONOLOGICAL SPLIT (80% train, 20% test)
# =====================================================

train_size = int(len(df) * 0.8)

# SVR split
X_train_svr = X_svr.iloc[:train_size]
X_test_svr = X_svr.iloc[train_size:]
y_train_svr = y_svr.iloc[:train_size]
y_test_svr = y_svr.iloc[train_size:]

# KNN split
X_train_knn = X_knn.iloc[:train_size]
X_test_knn = X_knn.iloc[train_size:]
y_train_knn = y_knn_encoded[:train_size]
y_test_knn = y_knn_encoded[train_size:]

print(f"\nTraining samples: {train_size}")
print(f"Testing samples:  {len(df) - train_size}")


# =====================================================
# 6. SCALE FEATURES (separate scalers for each model)
# =====================================================

scaler_svr = StandardScaler()
X_train_svr_scaled = scaler_svr.fit_transform(X_train_svr)
X_test_svr_scaled = scaler_svr.transform(X_test_svr)

scaler_knn = StandardScaler()
X_train_knn_scaled = scaler_knn.fit_transform(X_train_knn)
X_test_knn_scaled = scaler_knn.transform(X_test_knn)


# =====================================================
# 7. TRAIN SVR MODEL (Temperature Prediction)
# =====================================================

print("\n" + "=" * 60)
print("  TRAINING SVR MODEL (Temperature Prediction)")
print("=" * 60)

svr_model = LinearSVR(
    C=10,
    epsilon=0.1,
    max_iter=50000,
    random_state=42
)

svr_model.fit(X_train_svr_scaled, y_train_svr)
print("SVR training complete!")

# Evaluate SVR
y_pred_svr = svr_model.predict(X_test_svr_scaled)
mae = mean_absolute_error(y_test_svr, y_pred_svr)
rmse = np.sqrt(mean_squared_error(y_test_svr, y_pred_svr))
r2 = r2_score(y_test_svr, y_pred_svr)

print(f"  MAE  : {round(mae, 4)}")
print(f"  RMSE : {round(rmse, 4)}")
print(f"  R2   : {round(r2, 4)}")


# =====================================================
# 8. TRAIN KNN MODEL (Weather Classification)
# =====================================================

print("\n" + "=" * 60)
print("  TRAINING KNN MODEL (Weather Classification)")
print("=" * 60)

knn_model = KNeighborsClassifier(
    n_neighbors=5,
    weights="distance",
    metric="minkowski",
    p=2,
    n_jobs=-1
)

knn_model.fit(X_train_knn_scaled, y_train_knn)
print("KNN training complete!")

# Evaluate KNN
y_pred_knn = knn_model.predict(X_test_knn_scaled)
acc = accuracy_score(y_test_knn, y_pred_knn)

print(f"  Accuracy: {round(acc, 4)}")

print("\n" + "=" * 60)
print("  CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(
    y_test_knn,
    y_pred_knn,
    target_names=label_encoder.classes_
))


# =====================================================
# 9. COMBINED PREDICTION FUNCTION
# =====================================================

def predict_6h_ahead(temperature, humidity, pressure, wind_gust, wind_speed, wind_direction, cloudcover):
    """
    Predict BOTH temperature and weather 6 hours ahead.
    
    Parameters:
    -----------
    temperature    : float - Current temperature (°C)
    humidity       : float - Current humidity (%)
    pressure       : float - Current pressure (hPa)
    wind_gust      : float - Current wind gust (km/h)
    wind_speed     : float - Current wind speed (km/h)
    wind_direction : float - Current wind direction (degrees)
    cloudcover     : float - Current cloud cover (%)
    
    Returns:
    --------
    dict with predicted temperature and weather class
    """
    # SVR prediction (uses temp_lag1 = current temperature as proxy)
    svr_input = pd.DataFrame(
        [[temperature, humidity, pressure, wind_gust, wind_speed, cloudcover]],
        columns=svr_features
    )
    svr_input_scaled = scaler_svr.transform(svr_input)
    pred_temp = round(svr_model.predict(svr_input_scaled)[0], 2)
    
    # KNN prediction
    knn_input = pd.DataFrame(
        [[temperature, humidity, pressure, wind_speed, wind_direction, cloudcover]],
        columns=knn_features
    )
    knn_input_scaled = scaler_knn.transform(knn_input)
    pred_weather_encoded = knn_model.predict(knn_input_scaled)
    pred_weather = label_encoder.inverse_transform(pred_weather_encoded)[0]
    
    return {
        "predicted_temperature_6h": pred_temp,
        "predicted_weather_6h": pred_weather
    }


# =====================================================
# 10. VISUALIZATION
# =====================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Combined Model - Predict 6 Hours Ahead", fontsize=14, fontweight='bold')

# Plot 1: SVR - Actual vs Predicted Temperature
axes[0].scatter(y_test_svr, y_pred_svr, alpha=0.3, s=10, color='steelblue')
axes[0].plot([y_test_svr.min(), y_test_svr.max()], [y_test_svr.min(), y_test_svr.max()], 'r--', lw=2)
axes[0].set_xlabel("Actual Temperature (°C)")
axes[0].set_ylabel("Predicted Temperature (°C)")
axes[0].set_title(f"SVR: Temperature Prediction\nR²={round(r2,4)}, MAE={round(mae,4)}, RMSE={round(rmse,4)}")

# Plot 2: KNN - Confusion Matrix
cm = confusion_matrix(y_test_knn, y_pred_knn)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(ax=axes[1], cmap="Blues", colorbar=False)
axes[1].set_title(f"KNN: Weather Classification\nAccuracy={round(acc,4)}")

plt.tight_layout()
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)
plt.savefig(output_dir / "combined_prediction_results.png", dpi=150)
plt.show()


# =====================================================
# 11. EXAMPLE PREDICTIONS
# =====================================================

print("\n" + "=" * 70)
print("  COMBINED PREDICTIONS - 6 HOURS AHEAD")
print("=" * 70)

# Example 1: Hot & Humid
print("\n--- Example 1: Hot & Humid conditions ---")
result1 = predict_6h_ahead(
    temperature=35, humidity=70, pressure=1010,
    wind_gust=15, wind_speed=10, wind_direction=180, cloudcover=50
)
print(f"  CURRENT: temp=35, humidity=70, pressure=1010, wind_gust=15, wind_speed=10, wind_dir=180, cloud=50")
print(f"  >> Predicted Temperature in 6h: {result1['predicted_temperature_6h']}°C")
print(f"  >> Predicted Weather in 6h:     {result1['predicted_weather_6h']}")

# Example 2: Rainy conditions
print("\n--- Example 2: Rainy conditions ---")
result2 = predict_6h_ahead(
    temperature=28, humidity=93, pressure=1001,
    wind_gust=20, wind_speed=12, wind_direction=200, cloudcover=90
)
print(f"  CURRENT: temp=28, humidity=93, pressure=1001, wind_gust=20, wind_speed=12, wind_dir=200, cloud=90")
print(f"  >> Predicted Temperature in 6h: {result2['predicted_temperature_6h']}°C")
print(f"  >> Predicted Weather in 6h:     {result2['predicted_weather_6h']}")

# Example 3: Clear & Cool
print("\n--- Example 3: Clear & Cool conditions ---")
result3 = predict_6h_ahead(
    temperature=22, humidity=50, pressure=1015,
    wind_gust=8, wind_speed=5, wind_direction=90, cloudcover=10
)
print(f"  CURRENT: temp=22, humidity=50, pressure=1015, wind_gust=8, wind_speed=5, wind_dir=90, cloud=10")
print(f"  >> Predicted Temperature in 6h: {result3['predicted_temperature_6h']}°C")
print(f"  >> Predicted Weather in 6h:     {result3['predicted_weather_6h']}")

# Example 4: Cloudy & Windy
print("\n--- Example 4: Cloudy & Windy conditions ---")
result4 = predict_6h_ahead(
    temperature=27, humidity=85, pressure=1005,
    wind_gust=25, wind_speed=15, wind_direction=270, cloudcover=75
)
print(f"  CURRENT: temp=27, humidity=85, pressure=1005, wind_gust=25, wind_speed=15, wind_dir=270, cloud=75")
print(f"  >> Predicted Temperature in 6h: {result4['predicted_temperature_6h']}°C")
print(f"  >> Predicted Weather in 6h:     {result4['predicted_weather_6h']}")