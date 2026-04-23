"""
Smart Air Quality and Safety System
-----------------------------------
ML Model + Weekly Report Generation
Using a Deep Forest ensemble (Random Forest with deep trees)
Author: Assistant
Date: 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# 1. SYNTHETIC DATA GENERATION
# -------------------------------
def generate_synthetic_sensor_data(n_samples=10000, filename='sensor_data.xlsx'):
    """
    Create a realistic Excel file with sensor readings.
    Sensors: Optical Dust, DHT11 (temp, humidity), MQ6, MQ135, PIR, Ultrasonic, Humidifier Relay
    """
    np.random.seed(42)
    start_time = datetime(2025, 3, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=10*i) for i in range(n_samples)]

    # Sensor values with realistic ranges and correlations
    dust = np.random.gamma(2, 10, n_samples) + 10                 # Optical Dust Sensor (PM2.5 µg/m³)
    temperature = 20 + 5 * np.sin(np.linspace(0, 50, n_samples)) + np.random.normal(0, 1, n_samples)
    humidity = 50 + 10 * np.cos(np.linspace(0, 50, n_samples)) + np.random.normal(0, 3, n_samples)
    mq6 = np.random.beta(2, 5, n_samples) * 300 + 50             # LPG gas (ppm)
    mq135 = np.random.gamma(3, 30, n_samples) + 200             # CO2, NH3 (ppm)
    pir = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])      # Motion detected
    ultrasonic = np.random.uniform(20, 400, n_samples)           # Distance (cm)
    humidifier_relay = (humidity < 40).astype(int)              # Rule-based: ON when humidity low

    # Air Quality Index (target) – composite based on dust, MQ135, temperature, humidity
    aqi = (0.5 * dust +
           0.3 * (mq135 / 10) +
           0.1 * np.maximum(temperature - 25, 0) * 2 +
           0.1 * np.maximum(50 - humidity, 0) +
           np.random.normal(0, 5, n_samples))
    aqi = np.clip(aqi, 0, 300).astype(int)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'dust': dust.round(1),
        'temperature': temperature.round(1),
        'humidity': humidity.round(1),
        'mq6': mq6.round(1),
        'mq135': mq135.round(1),
        'pir': pir,
        'ultrasonic': ultrasonic.round(1),
        'humidifier_relay': humidifier_relay,
        'aqi': aqi
    })

    df.to_excel(filename, index=False)
    print(f"[INFO] Synthetic sensor data saved to {filename}")
    return df

# -------------------------------
# 2. DATA LOADING
# -------------------------------
def load_sensor_data(filename='sensor_data.xlsx'):
    """Load Excel sensor data; if file missing, generate synthetic data."""
    try:
        df = pd.read_excel(filename)
        print(f"[INFO] Loaded {len(df)} records from {filename}")
    except FileNotFoundError:
        print(f"[WARNING] {filename} not found. Generating synthetic data...")
        df = generate_synthetic_sensor_data(filename=filename)
    return df

# -------------------------------
# 3. FEATURE ENGINEERING
# -------------------------------
def preprocess_data(df):
    """
    Convert timestamp, create time‑based features, and handle missing values.
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Time features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek  # 0=Monday
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    # Rolling averages (last 6 readings = 1 hour)
    df['dust_1h_avg'] = df['dust'].rolling(6, min_periods=1).mean()
    df['mq135_1h_avg'] = df['mq135'].rolling(6, min_periods=1).mean()
    df['temperature_1h_avg'] = df['temperature'].rolling(6, min_periods=1).mean()
    df['humidity_1h_avg'] = df['humidity'].rolling(6, min_periods=1).mean()

    # Interaction features
    df['dust_mq135'] = df['dust'] * df['mq135'] / 1000
    df['temp_humidity'] = df['temperature'] * df['humidity'] / 100

    # Drop rows with NaN from rolling windows (keep only first row)
    df = df.dropna().reset_index(drop=True)

    return df

# -------------------------------
# 4. MODEL TRAINING (DEEP FOREST STYLE)
# -------------------------------
def train_air_quality_model(df, target_col='aqi'):
    """
    Train a Random Forest with many deep trees – a simplified Deep Forest.
    For a full Deep Forest, you would use the gcForest library.
    """
    # Define feature columns (exclude timestamp, target, and non‑informative columns)
    exclude_cols = ['timestamp', target_col, 'pir', 'ultrasonic', 'humidifier_relay']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X = df[feature_cols]
    y = df[target_col]

    # Train/test split (time‑aware: use last 20% as test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Scale features (optional for tree models, but can help with very large numbers)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Deep‑Forest‑like ensemble: many deep trees
    model = RandomForestRegressor(
        n_estimators=200,          # many trees
        max_depth=30,             # deep trees
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n[ML MODEL] Random Forest (deep trees) Performance:")
    print(f"  Mean Absolute Error (AQI): {mae:.2f}")
    print(f"  R² Score: {r2:.3f}")
    print(f"  Feature importance available.")

    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 5 important features:")
    print(importance.head(5).to_string(index=False))

    return model, scaler, feature_cols

# -------------------------------
# 5. WEEKLY REPORT GENERATION
# -------------------------------
def generate_weekly_report(df, model, scaler, feature_cols, output_prefix='weekly_report'):
    """
    For the most recent complete week of data:
      - Predict AQI for every timestamp
      - Compute daily aggregates (mean, max, min)
      - Plot trends
      - Generate safety alerts
      - Save report as Excel + PNG
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Find the latest complete week (Monday to Sunday)
    last_date = df['timestamp'].max().normalize()
    last_monday = last_date - timedelta(days=last_date.weekday())
    if last_monday == last_date and last_date.weekday() == 0:
        last_monday = last_monday - timedelta(days=7)
    week_start = last_monday
    week_end = week_start + timedelta(days=6, hours=23, minutes=59)

    mask = (df['timestamp'] >= week_start) & (df['timestamp'] <= week_end)
    week_df = df.loc[mask].copy()

    if week_df.empty:
        print("[WARNING] No data for the most recent complete week. Using last 7 days of data.")
        week_df = df.iloc[-7*24*6:].copy()  # approx 6 readings/hour * 24h * 7days
        week_start = week_df['timestamp'].min().date()
        week_end = week_df['timestamp'].max().date()

    print(f"\n[REPORT] Generating report for week: {week_start.date()} to {week_end.date()}")

    # Predict AQI using the model
    X_week = week_df[feature_cols]
    X_week_scaled = scaler.transform(X_week)
    week_df['predicted_aqi'] = model.predict(X_week_scaled)

    # Also compute safety indicators based on raw sensor thresholds
    week_df['gas_leak_alert'] = (week_df['mq6'] > 200).astype(int)       # MQ6 high → LPG leak
    week_df['dust_alert'] = (week_df['dust'] > 50).astype(int)           # PM2.5 > 50 µg/m³
    week_df['occupancy'] = (week_df['pir'] == 1) & (week_df['ultrasonic'] < 100)  # PIR + distance < 1m
    week_df['humidifier_active'] = week_df['humidifier_relay'] == 1

    # Daily aggregates
    week_df['date'] = week_df['timestamp'].dt.date
    daily_stats = week_df.groupby('date').agg(
        avg_aqi=('predicted_aqi', 'mean'),
        max_aqi=('predicted_aqi', 'max'),
        min_aqi=('predicted_aqi', 'min'),
        avg_dust=('dust', 'mean'),
        avg_temperature=('temperature', 'mean'),
        avg_humidity=('humidity', 'mean'),
        gas_leak_events=('gas_leak_alert', 'sum'),
        dust_alert_events=('dust_alert', 'sum'),
        occupancy_count=('occupancy', 'sum'),
        humidifier_on_hours=('humidifier_relay', lambda x: x.sum() / 6)  # 6 readings/hour
    ).round(1)
    daily_stats['aqi_category'] = pd.cut(daily_stats['avg_aqi'],
                                         bins=[0, 50, 100, 150, 200, 300],
                                         labels=['Good', 'Moderate', 'Unhealthy (Sensitive)',
                                                 'Unhealthy', 'Very Unhealthy'])

    # ---------------------------
    # Create visualisations
    # ---------------------------
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: AQI trend over the week
    ax = axes[0, 0]
    ax.plot(week_df['timestamp'], week_df['predicted_aqi'], color='steelblue', linewidth=0.8)
    ax.axhline(y=50, color='green', linestyle='--', alpha=0.7, label='Good (50)')
    ax.axhline(y=100, color='orange', linestyle='--', alpha=0.7, label='Moderate (100)')
    ax.axhline(y=150, color='red', linestyle='--', alpha=0.7, label='Unhealthy (150)')
    ax.set_title('Predicted AQI Trend - Weekly')
    ax.set_xlabel('Time')
    ax.set_ylabel('AQI')
    ax.legend()

    # Plot 2: Daily average AQI
    ax = axes[0, 1]
    days = daily_stats.index.astype(str)
    colors = ['green' if x == 'Good' else 'orange' if x == 'Moderate' else 'red' for x in daily_stats['aqi_category']]
    ax.bar(days, daily_stats['avg_aqi'], color=colors)
    ax.set_title('Daily Average AQI')
    ax.set_xlabel('Date')
    ax.set_ylabel('AQI')
    ax.tick_params(axis='x', rotation=45)

    # Plot 3: Sensor readings (dust, MQ135, temperature scaled)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1, = ax.plot(week_df['timestamp'], week_df['dust'], 'b-', alpha=0.7, label='Dust (PM2.5)')
    l2, = ax.plot(week_df['timestamp'], week_df['mq135']/10, 'g-', alpha=0.7, label='MQ135/10')
    l3, = ax2.plot(week_df['timestamp'], week_df['temperature'], 'r-', alpha=0.7, label='Temperature')
    ax.set_xlabel('Time')
    ax.set_ylabel('Dust / MQ135')
    ax2.set_ylabel('Temperature (°C)')
    ax.legend([l1, l2, l3], ['Dust', 'MQ135/10', 'Temperature'], loc='upper left')
    ax.set_title('Key Sensor Readings')

    # Plot 4: Safety alerts heatmap (by hour of day)
    ax = axes[1, 1]
    week_df['hour'] = week_df['timestamp'].dt.hour
    week_df['day_name'] = week_df['timestamp'].dt.day_name()
    alert_pivot = week_df.pivot_table(index='day_name', columns='hour',
                                      values='gas_leak_alert', aggfunc='sum')
    # Reorder days
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    alert_pivot = alert_pivot.reindex(day_order)
    sns.heatmap(alert_pivot, cmap='Reds', ax=ax, cbar_kws={'label': 'Gas leak alerts'})
    ax.set_title('Gas Leak Alerts by Hour / Day')

    plt.tight_layout()
    report_plot_file = f"{output_prefix}_plots.png"
    plt.savefig(report_plot_file, dpi=150)
    print(f"[REPORT] Plots saved to {report_plot_file}")

    # ---------------------------
    # Save report as Excel
    # ---------------------------
    report_file = f"{output_prefix}_{week_start.date()}_to_{week_end.date()}.xlsx"
    with pd.ExcelWriter(report_file, engine='openpyxl') as writer:
        daily_stats.to_excel(writer, sheet_name='Daily Summary')
        week_df[['timestamp', 'dust', 'temperature', 'humidity', 'mq6', 'mq135',
                 'pir', 'ultrasonic', 'predicted_aqi', 'gas_leak_alert',
                 'dust_alert', 'occupancy', 'humidifier_active']].to_excel(
            writer, sheet_name='Hourly Data', index=False)

    print(f"[REPORT] Excel report saved to {report_file}")

    # Print summary to console
    print("\n========== WEEKLY AIR QUALITY SUMMARY ==========")
    print(daily_stats.to_string())
    print("================================================\n")

    return daily_stats, week_df

# -------------------------------
# 6. MAIN PIPELINE
# -------------------------------
def main():
    print("="*60)
    print("   Smart Air Quality and Safety System")
    print("   ML Model (Deep Forest Ensemble) + Weekly Reporting")
    print("="*60)

    # Step 1: Load data
    df = load_sensor_data('sensor_data.xlsx')

    # Step 2: Preprocess & feature engineering
    df = preprocess_data(df)

    # Step 3: Train model
    model, scaler, feature_cols = train_air_quality_model(df)

    # Step 4: Generate weekly report
    generate_weekly_report(df, model, scaler, feature_cols)

    print("\n[SUCCESS] System completed. Check the generated report files.\n")

if __name__ == "__main__":
    main()