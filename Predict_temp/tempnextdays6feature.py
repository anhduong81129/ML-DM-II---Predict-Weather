# =====================================================
# PREDICT TEMPERATURE 6 HOURS AHEAD
# USING 6 FEATURES: temp_lag1, humidity, pressure, wind_gust, wind_speed, cloudcover
# COMPARE: Before PCA vs After PCA
# MODELS: Linear Regression, Random Forest, SVR
# =====================================================

import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =====================================================
# 1. LOAD DATA
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "Datasets" / "weather_data_final_cleaned.csv"

df = pd.read_csv(data_path, parse_dates=["time"])
df = df.sort_values("time").set_index("time")

print(f"Loaded {len(df)} rows (continuous hourly data)")


# =====================================================
# 2. CREATE TARGET AND LAG FEATURE
# =====================================================

# Target: temperature 6 hours ahead (shift(-6) = 6 rows = 6 hours)
df["temp_t_plus_6"] = df["temperature"].shift(-6)

# Feature: previous temperature (lag 1 hour)
df["temp_lag1"] = df["temperature"].shift(1)

df = df.dropna(subset=["temp_t_plus_6", "temp_lag1"])

print(f"Usable rows after dropna: {len(df)}")


# =====================================================
# 3. DEFINE FEATURES & TARGET (6 FEATURES)
# =====================================================

features = ["temp_lag1", "humidity", "pressure", "wind_gust", "wind_speed", "cloudcover"]

X = df[features]
y = df["temp_t_plus_6"]


# =====================================================
# 4. CHRONOLOGICAL SPLIT
# =====================================================

train_size = int(len(df) * 0.8)

X_train = X.iloc[:train_size]
X_test = X.iloc[train_size:]

y_train = y.iloc[:train_size]
y_test = y.iloc[train_size:]


# =====================================================
# 5. SCALE FEATURES
# =====================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =====================================================
# 6. APPLY PCA (retain 95% variance)
# =====================================================

pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"Original number of features: {X_train_scaled.shape[1]}")
print(f"PCA components retained:     {pca.n_components_}")
print(f"Explained variance ratio:    {np.round(pca.explained_variance_ratio_, 4)}")
print(f"Total variance retained:     {round(sum(pca.explained_variance_ratio_) * 100, 2)}%")


# =====================================================
# 7. HELPER: TRAIN, PREDICT & EVALUATE
# =====================================================

def evaluate_models(X_tr, X_te, X_tr_sc, X_te_sc, y_tr, y_te, label):
    """Train and evaluate all models, return results list."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),
        "SVR": LinearSVR(
            C=10,
            epsilon=0.1,
            max_iter=50000,
            random_state=42
        )
    }

    results = []

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")

    for name, model in models.items():
        if name == "SVR":
            model.fit(X_tr_sc, y_tr)
            y_pred = model.predict(X_te_sc)
        else:
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

        mae = mean_absolute_error(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2 = r2_score(y_te, y_pred)

        results.append({
            "Model": name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4)
        })

        print(f"\n  {name}:")
        print(f"    MAE  : {round(mae, 4)}")
        print(f"    RMSE : {round(rmse, 4)}")
        print(f"    R2   : {round(r2, 4)}")

    return models, results


# =====================================================
# 8. EVALUATE WITHOUT PCA
# =====================================================

models_no_pca, results_no_pca = evaluate_models(
    X_train, X_test, X_train_scaled, X_test_scaled,
    y_train, y_test, "WITHOUT PCA (6 original features)"
)


# =====================================================
# 9. EVALUATE WITH PCA
# =====================================================

models_pca, results_pca = evaluate_models(
    X_train_pca, X_test_pca, X_train_pca, X_test_pca,
    y_train, y_test, f"WITH PCA ({pca.n_components_} components)"
)


# =====================================================
# 10. SIDE-BY-SIDE COMPARISON TABLE
# =====================================================

print("\n" + "=" * 70)
print("  COMPARISON: WITHOUT PCA vs WITH PCA (6 Features)")
print("=" * 70)

df_no_pca = pd.DataFrame(results_no_pca)
df_pca = pd.DataFrame(results_pca)

comparison = df_no_pca.merge(df_pca, on="Model", suffixes=(" (No PCA)", " (PCA)"))
print(comparison.to_string(index=False))

print("\n--- R2 Difference (PCA - No PCA) ---")
for i, row in comparison.iterrows():
    diff = row["R2 (PCA)"] - row["R2 (No PCA)"]
    direction = "+" if diff >= 0 else ""
    print(f"  {row['Model']:20s}: {direction}{round(diff, 4)}")

best_no_pca = df_no_pca.loc[df_no_pca["R2"].idxmax()]
best_pca = df_pca.loc[df_pca["R2"].idxmax()]
print(f"\nBest Without PCA: {best_no_pca['Model']} (R2 = {best_no_pca['R2']})")
print(f"Best With PCA:    {best_pca['Model']} (R2 = {best_pca['R2']})")


# =====================================================
# 11. VISUALIZATION
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Bar chart: R2 comparison
models_names = df_no_pca["Model"].tolist()
x = np.arange(len(models_names))
width = 0.35

axes[0, 0].bar(x - width/2, df_no_pca["R2"], width, label="No PCA", color="steelblue")
axes[0, 0].bar(x + width/2, df_pca["R2"], width, label="With PCA", color="darkorange")
axes[0, 0].set_xlabel("Model")
axes[0, 0].set_ylabel("R2 Score")
axes[0, 0].set_title("R2 Comparison: No PCA vs PCA (6 Features)")
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(models_names, rotation=15)
axes[0, 0].legend()
axes[0, 0].set_ylim(0, 1)

# Bar chart: MAE comparison
axes[0, 1].bar(x - width/2, df_no_pca["MAE"], width, label="No PCA", color="steelblue")
axes[0, 1].bar(x + width/2, df_pca["MAE"], width, label="With PCA", color="darkorange")
axes[0, 1].set_xlabel("Model")
axes[0, 1].set_ylabel("MAE")
axes[0, 1].set_title("MAE Comparison: No PCA vs PCA (6 Features)")
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(models_names, rotation=15)
axes[0, 1].legend()

# Scatter plot: Actual vs Predicted (Best No PCA model)
best_model_name = best_no_pca["Model"]
best_model = models_no_pca[best_model_name]
if best_model_name == "SVR":
    y_pred_best = best_model.predict(X_test_scaled)
else:
    y_pred_best = best_model.predict(X_test)

axes[1, 0].scatter(y_test, y_pred_best, alpha=0.5, s=10, color="steelblue")
axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 0].set_xlabel("Actual Temperature")
axes[1, 0].set_ylabel("Predicted Temperature")
axes[1, 0].set_title(f"Actual vs Predicted - {best_model_name} (No PCA)")

# Scatter plot: Actual vs Predicted (Best PCA model)
best_model_pca_name = best_pca["Model"]
best_model_pca = models_pca[best_model_pca_name]
y_pred_pca_best = best_model_pca.predict(X_test_pca)

axes[1, 1].scatter(y_test, y_pred_pca_best, alpha=0.5, s=10, color="darkorange")
axes[1, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1, 1].set_xlabel("Actual Temperature")
axes[1, 1].set_ylabel("Predicted Temperature")
axes[1, 1].set_title(f"Actual vs Predicted - {best_model_pca_name} (With PCA)")

plt.tight_layout()
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

plt.savefig(output_dir / "temp_prediction_6features.png", dpi=150)
plt.show()


# =====================================================
# 12. EXAMPLE INPUT & OUTPUT
# =====================================================

new_temp_lag1 = 35
new_humidity = 70
new_pressure = 1010
new_wind_gust = 15
new_wind_speed = 10
new_cloudcover = 50

new_input = pd.DataFrame(
    [[new_temp_lag1, new_humidity, new_pressure, new_wind_gust, new_wind_speed, new_cloudcover]],
    columns=features
)

new_input_scaled = scaler.transform(new_input)
new_input_pca = pca.transform(new_input_scaled)

print("\n===== Custom Input Predictions =====")
print(f"  temp_lag1={new_temp_lag1}, humidity={new_humidity}, pressure={new_pressure}, wind_gust={new_wind_gust}, wind_speed={new_wind_speed}, cloudcover={new_cloudcover}")

print("\n  Without PCA:")
for name, model in models_no_pca.items():
    if name == "SVR":
        pred = model.predict(new_input_scaled)
    else:
        pred = model.predict(new_input)
    print(f"    {name:20s} => Predicted T+6: {round(pred[0], 2)}")

print("\n  With PCA:")
for name, model in models_pca.items():
    pred = model.predict(new_input_pca)
    print(f"    {name:20s} => Predicted T+6: {round(pred[0], 2)}")
