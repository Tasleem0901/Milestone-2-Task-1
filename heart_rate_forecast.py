
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

# ===============================
# 2. Create Sample Heart Rate Data
# ===============================
np.random.seed(42)  # For reproducibility
dates = pd.date_range(start='2024-01-01', periods=60)
heart_rate = 70 + np.sin(np.linspace(0, 3*np.pi, 60)) * 5 + np.random.normal(0, 2, 60)

# Create DataFrame with Prophet format (ds = date, y = value)
df = pd.DataFrame({'ds': dates, 'y': heart_rate})

# Display first few rows
print("📊 Sample Heart Rate Data (First 5 Days):")
print(df.head(), "\n")

# ===============================
# 3. Save Original Data
# ===============================
df.to_csv("heart_rate_data.csv", index=False)
print("✅ Saved original heart rate data to 'heart_rate_data.csv'\n")

# ===============================
# 4. Fit Prophet Model
# ===============================
model = Prophet(daily_seasonality=True)
model.fit(df)

# ===============================
# 5. Forecast Next 14 Days
# ===============================
future = model.make_future_dataframe(periods=14)
forecast = model.predict(future)

# Display forecasted values
print("🔮 Forecast (Last 5 Days):")
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(), "\n")
#yhat_lower = predicted value of lower confidence interval,
#yhat_upper = predicted value of upper confidence interval)

# ===============================
# 6. Save Forecast Results
# ===============================
forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv("heart_rate_forecast.csv", index=False)
print("✅ Saved forecast results to 'heart_rate_forecast.csv'\n")

# ===============================
# 7. Visualize Results
# ===============================
fig1 = model.plot(forecast)
plt.title("Heart Rate Forecast (Actual + 14-Day Prediction)", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Heart Rate (bpm)")
plt.savefig("forecast_plot.png")  # Save the plot as image
plt.show()
print("✅ Saved forecast plot as 'forecast_plot.png'\n")

# Optional: view trend components
model.plot_components(forecast)
plt.show()

# ===============================
# 8. Calculate Mean Absolute Error (MAE)
# ===============================
# Simulate a train-test split (first 50 for training, last 10 for testing)
train = df.iloc[:50]
test = df.iloc[50:]

model2 = Prophet(daily_seasonality=True)
model2.fit(train)

future2 = model2.make_future_dataframe(periods=10)
forecast2 = model2.predict(future2)

# Compare predicted vs actual for last 10 days
pred = forecast2.iloc[-10:]['yhat'].values
mae = mean_absolute_error(test['y'].values, pred)

print(f"📉 Mean Absolute Error (MAE): {mae:.2f} bpm\n")

# ===============================
# 9. Interpretation
# ===============================

# Forecasted heart rate for Day 67 (index 66)
day_67 = forecast.iloc[66]
print("📅 Forecast for Day 67:")
print(day_67[['ds', 'yhat', 'yhat_lower', 'yhat_upper']], "\n")

# --- Answers ---
# Answer 1: Forecasted heart rate for Day 67 ≈ yhat value
print(f"✅ Answer 1: Forecasted Heart Rate for Day 67 ≈ {day_67['yhat']:.2f} bpm")

# Answer 2: Interpretation of Confidence Interval
print("✅ Answer 2: The confidence interval (yhat_lower, yhat_upper) shows the range where the true heart rate is likely to fall,")
print("             typically with 95% confidence. It quantifies prediction uncertainty.")
