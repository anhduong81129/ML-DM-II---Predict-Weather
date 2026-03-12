BASE_DIR = Path(__file__).resolve().parent.parent
data_path = BASE_DIR / "Datasets" / "weather_data_final_cleaned.csv"

df = pd.read_csv(data_path, parse_dates=["time"])
df = df.sort_values("time").set_index("time")