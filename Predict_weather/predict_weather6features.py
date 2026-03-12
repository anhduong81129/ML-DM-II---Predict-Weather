# =====================================================
# WEATHER CLASSIFICATION - PREDICT 6 HOURS AHEAD
# INPUT:  6 FEATURES (current time): temperature, humidity, pressure, wind_speed, wind_direction, cloudcover
# OUTPUT: weather_main 6 HOURS LATER
# COMPARE: Before PCA vs After PCA
# MODELS: Random Forest, SVM, Logistic Regression, KNN
# =====================================================

import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


# =====================================================
# 1. LOAD DATA
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "Datasets" / "weather_data_final_cleaned.csv"

df = pd.read_csv(data_path, parse_dates=["time"])
df = df.sort_values("time").set_index("time")

print(f"Loaded {len(df)} rows")
print(f"Weather classes: {df['weather_main'].unique()}")


# =====================================================
# 2. DETECT TIME INTERVAL & CALCULATE SHIFT FOR 6 HOURS
# =====================================================

# Try to find and parse datetime column
datetime_col = None
for col in df.columns:
    if any(kw in col.lower() for kw in ['date', 'time', 'datetime', 'timestamp', 'dt']):
        datetime_col = col
        break

if datetime_col is None:
    for col in df.select_dtypes(include=['object']).columns:
        try:
            pd.to_datetime(df[col].head(10))
            datetime_col = col
            break
        except:
            continue

if datetime_col is not None:
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
    df = df.sort_values(datetime_col).reset_index(drop=True)
    time_diff = df[datetime_col].diff().median()
    if pd.notna(time_diff) and time_diff.total_seconds() > 0:
        hours_per_row = time_diff.total_seconds() / 3600
        SHIFT = max(1, int(round(6 / hours_per_row)))
    else:
        SHIFT = 6
    print(f"Datetime column: '{datetime_col}', interval: {time_diff}, SHIFT={SHIFT} rows for 6 hours")
else:
    SHIFT = 6
    print(f"No datetime column found. Assuming hourly data, SHIFT={SHIFT} rows for 6 hours")


# =====================================================
# 3. DEFINE FEATURES & CREATE 6-HOUR-AHEAD TARGET
# =====================================================

features = ["temperature", "humidity", "pressure", "wind_speed", "wind_direction", "cloudcover"]

# Target = weather_main shifted UP by SHIFT rows (i.e., the weather 6 hours later)
df["weather_main_6h_ahead"] = df["weather_main"].shift(-SHIFT)

# Drop rows where the future target is NaN (last SHIFT rows)
df = df.dropna(subset=["weather_main_6h_ahead"]).reset_index(drop=True)

X = df[features]
y = df["weather_main_6h_ahead"]

print(f"\nAfter shifting, dataset size: {len(df)} rows")
print(f"Input features (current time):  {features}")
print(f"Output target (6 hours later):  weather_main_6h_ahead")
print(f"Target classes: {y.unique()}")


# =====================================================
# 4. ENCODE LABELS
# =====================================================

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"Classes: {label_encoder.classes_}")


# =====================================================
# 5. TRAIN/TEST SPLIT (stratified)
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")


# =====================================================
# 6. SCALE FEATURES
# =====================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =====================================================
# 7. APPLY PCA (retain 95% variance)
# =====================================================

pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"\nOriginal number of features: {X_train_scaled.shape[1]}")
print(f"PCA components retained:     {pca.n_components_}")
print(f"Explained variance ratio:    {np.round(pca.explained_variance_ratio_, 4)}")
print(f"Total variance retained:     {round(sum(pca.explained_variance_ratio_) * 100, 2)}%")


# =====================================================
# 8. HELPER: TRAIN, PREDICT & EVALUATE
# =====================================================

def evaluate_models(X_tr, X_te, X_tr_sc, X_te_sc, y_tr, y_te, label):
    """Train and evaluate all models, return results list."""
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "SVM": LinearSVC(
            C=1.0,
            max_iter=10000,
            tol=1e-3,
            class_weight="balanced",
            random_state=42,
            dual=False
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            metric="minkowski",
            p=2,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")

    for name, model in models.items():
        start_time = time.time()
        
        # All models use scaled data for consistency
        model.fit(X_tr_sc, y_tr)
        y_pred = model.predict(X_te_sc)
        
        train_time = time.time() - start_time

        acc = accuracy_score(y_te, y_pred)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4)
        })

        trained_models[name] = model

        print(f"\n  {name}:")
        print(f"    Accuracy: {round(acc, 4)}")
        print(f"    Time: {round(train_time, 2)}s")

    return trained_models, results


# =====================================================
# 9. EVALUATE WITHOUT PCA
# =====================================================

models_no_pca, results_no_pca = evaluate_models(
    X_train, X_test, X_train_scaled, X_test_scaled,
    y_train, y_test, "WITHOUT PCA (6 original features) - Predict 6h Ahead"
)


# =====================================================
# 10. EVALUATE WITH PCA
# =====================================================

models_pca, results_pca = evaluate_models(
    X_train_pca, X_test_pca, X_train_pca, X_test_pca,
    y_train, y_test, f"WITH PCA ({pca.n_components_} components) - Predict 6h Ahead"
)


# =====================================================
# 11. SIDE-BY-SIDE COMPARISON TABLE
# =====================================================

print("\n" + "=" * 60)
print("  COMPARISON: WITHOUT PCA vs WITH PCA (6 Features)")
print("  TARGET: weather_main 6 HOURS AHEAD")
print("=" * 60)

df_no_pca = pd.DataFrame(results_no_pca)
df_pca = pd.DataFrame(results_pca)

comparison = df_no_pca.merge(df_pca, on="Model", suffixes=(" (No PCA)", " (PCA)"))
print(comparison.to_string(index=False))

print("\n--- Accuracy Difference (PCA - No PCA) ---")
for i, row in comparison.iterrows():
    diff = row["Accuracy (PCA)"] - row["Accuracy (No PCA)"]
    direction = "+" if diff >= 0 else ""
    print(f"  {row['Model']:20s}: {direction}{round(diff, 4)}")

best_no_pca = df_no_pca.loc[df_no_pca["Accuracy"].idxmax()]
best_pca = df_pca.loc[df_pca["Accuracy"].idxmax()]
print(f"\nBest Without PCA: {best_no_pca['Model']} (Accuracy = {best_no_pca['Accuracy']})")
print(f"Best With PCA:    {best_pca['Model']} (Accuracy = {best_pca['Accuracy']})")


# =====================================================
# 12. DETAILED CLASSIFICATION REPORT (Best Model)
# =====================================================

print("\n" + "=" * 60)
print("  CLASSIFICATION REPORT - Best Model (No PCA)")
print("  TARGET: weather_main 6 HOURS AHEAD")
print("=" * 60)

best_model_name = best_no_pca["Model"]
best_model = models_no_pca[best_model_name]

y_pred_best = best_model.predict(X_test_scaled)

print(f"\nModel: {best_model_name}")
print(classification_report(
    y_test,
    y_pred_best,
    target_names=label_encoder.classes_
))


# =====================================================
# 13. VISUALIZATION
# =====================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Weather Classification - Predict 6 Hours Ahead", fontsize=14, fontweight='bold')

# Bar chart: Accuracy comparison
models_names = df_no_pca["Model"].tolist()
x = np.arange(len(models_names))
width = 0.35

axes[0, 0].bar(x - width/2, df_no_pca["Accuracy"], width, label="No PCA", color="steelblue")
axes[0, 0].bar(x + width/2, df_pca["Accuracy"], width, label="With PCA", color="darkorange")
axes[0, 0].set_xlabel("Model")
axes[0, 0].set_ylabel("Accuracy")
axes[0, 0].set_title("Accuracy Comparison: No PCA vs PCA")
axes[0, 0].set_xticks(x)
axes[0, 0].set_xticklabels(models_names, rotation=15)
axes[0, 0].legend()
axes[0, 0].set_ylim(0, 1)

# Confusion Matrix - Best No PCA model
cm_no_pca = confusion_matrix(y_test, y_pred_best)
disp1 = ConfusionMatrixDisplay(confusion_matrix=cm_no_pca, display_labels=label_encoder.classes_)
disp1.plot(ax=axes[0, 1], cmap="Blues", colorbar=False)
axes[0, 1].set_title(f"Confusion Matrix - {best_model_name} (No PCA)")

# Confusion Matrix - Best PCA model
best_model_pca_name = best_pca["Model"]
best_model_pca = models_pca[best_model_pca_name]
y_pred_pca_best = best_model_pca.predict(X_test_pca)

cm_pca = confusion_matrix(y_test, y_pred_pca_best)
disp2 = ConfusionMatrixDisplay(confusion_matrix=cm_pca, display_labels=label_encoder.classes_)
disp2.plot(ax=axes[1, 0], cmap="Oranges", colorbar=False)
axes[1, 0].set_title(f"Confusion Matrix - {best_model_pca_name} (With PCA)")

# Feature Importance (Random Forest only)
if "Random Forest" in models_no_pca:
    rf_model = models_no_pca["Random Forest"]
    importances = rf_model.feature_importances_
    axes[1, 1].barh(features, importances, color="steelblue")
    axes[1, 1].set_xlabel("Importance")
    axes[1, 1].set_title("Feature Importance (Random Forest)")
else:
    axes[1, 1].text(0.5, 0.5, "Feature importance\nnot available", 
                     ha='center', va='center', fontsize=12)
    axes[1, 1].set_title("Feature Importance")

plt.tight_layout()
output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

plt.savefig(output_dir / "weather_prediction_6features.png", dpi=150)
plt.show()


# =====================================================
# 14. EXAMPLE INPUT & OUTPUT (PREDICT 6 HOURS AHEAD)
# =====================================================

print("\n" + "=" * 60)
print("  EXAMPLE: PREDICT WEATHER 6 HOURS AHEAD FROM CURRENT CONDITIONS")
print("=" * 60)

# Example 1: Rainy conditions NOW -> predict weather 6h later
print("\n--- Example 1: Current rainy conditions ---")
example1 = {"temperature": 28, "humidity": 93, "pressure": 1001, "wind_speed": 2.5, "wind_direction": 180, "cloudcover": 90}
input1 = pd.DataFrame([example1])
input1_scaled = scaler.transform(input1)
pred1 = models_no_pca["Random Forest"].predict(input1_scaled)
print(f"  CURRENT: temperature={example1['temperature']}, humidity={example1['humidity']}, pressure={example1['pressure']}, wind_speed={example1['wind_speed']}, wind_direction={example1['wind_direction']}, cloudcover={example1['cloudcover']}")
print(f"  PREDICTED WEATHER IN 6 HOURS: {label_encoder.inverse_transform(pred1)[0]}")

# Example 2: Cloudy conditions NOW
print("\n--- Example 2: Current cloudy conditions ---")
example2 = {"temperature": 27, "humidity": 85, "pressure": 1005, "wind_speed": 3.0, "wind_direction": 200, "cloudcover": 75}
input2 = pd.DataFrame([example2])
input2_scaled = scaler.transform(input2)
pred2 = models_no_pca["Random Forest"].predict(input2_scaled)
print(f"  CURRENT: temperature={example2['temperature']}, humidity={example2['humidity']}, pressure={example2['pressure']}, wind_speed={example2['wind_speed']}, wind_direction={example2['wind_direction']}, cloudcover={example2['cloudcover']}")
print(f"  PREDICTED WEATHER IN 6 HOURS: {label_encoder.inverse_transform(pred2)[0]}")

# Example 3: Clear conditions NOW
print("\n--- Example 3: Current clear conditions ---")
example3 = {"temperature": 32, "humidity": 50, "pressure": 1015, "wind_speed": 2.0, "wind_direction": 90, "cloudcover": 10}
input3 = pd.DataFrame([example3])
input3_scaled = scaler.transform(input3)
pred3 = models_no_pca["Random Forest"].predict(input3_scaled)
print(f"  CURRENT: temperature={example3['temperature']}, humidity={example3['humidity']}, pressure={example3['pressure']}, wind_speed={example3['wind_speed']}, wind_direction={example3['wind_direction']}, cloudcover={example3['cloudcover']}")
print(f"  PREDICTED WEATHER IN 6 HOURS: {label_encoder.inverse_transform(pred3)[0]}")

# Custom input prediction - all models
print("\n--- Custom Input (All Models) ---")
new_temperature = 28
new_humidity = 90
new_pressure = 1002
new_wind_speed = 2.5
new_wind_degree = 180
new_cloudcover = 85

new_input = pd.DataFrame(
    [[new_temperature, new_humidity, new_pressure, new_wind_speed, new_wind_degree, new_cloudcover]],
    columns=features
)

new_input_scaled = scaler.transform(new_input)
new_input_pca = pca.transform(new_input_scaled)

print(f"  CURRENT CONDITIONS: temperature={new_temperature}, humidity={new_humidity}, pressure={new_pressure}, wind_speed={new_wind_speed}, wind_direction={new_wind_degree}, cloudcover={new_cloudcover}")

print("\n  Without PCA - PREDICTED WEATHER IN 6 HOURS:")
for name, model in models_no_pca.items():
    pred = model.predict(new_input_scaled)
    pred_label = label_encoder.inverse_transform(pred)[0]
    print(f"    {name:20s} => {pred_label}")

print("\n  With PCA - PREDICTED WEATHER IN 6 HOURS:")
for name, model in models_pca.items():
    pred = model.predict(new_input_pca)
    pred_label = label_encoder.inverse_transform(pred)[0]
    print(f"    {name:20s} => {pred_label}")