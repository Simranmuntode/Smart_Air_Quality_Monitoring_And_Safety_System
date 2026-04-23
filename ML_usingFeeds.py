"""
Smart Air Quality and Safety System
-----------------------------------
ML Model + Weekly Report Generation
Adapted for real sensor CSV: feeds (1).csv
Sensors: Optical Dust, DHT11, MQ6, MQ135, PIR, Ultrasonic, Humidifier Relay (derived)
Author: Assistant
Date: 2026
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

# ------------------------------------------------------------
# 1. LOAD AND MAP SENSOR DATA FROM CSV
# ------------------------------------------------------------
def load_and_clean_sensor_data(csv_path='feeds (1).csv'):
    df = pd.read_csv(csv_path, parse_dates=['created_at'])
    df.rename(columns={'created_at': 'timestamp'}, inplace=True)

    sensor_cols = ['field1', 'field2', 'field3', 'field4', 'field5', 'field6']
    for col in sensor_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df.rename(columns={
        'field1': 'temperature',
        'field2': 'humidity',
        'field3': 'dust',
        'field4': 'mq135',
        'field5': 'pir',
        'field6': 'ultrasonic'
    }, inplace=True)

    df['pir'] = (df['pir'] > 0).astype(int)
    df.loc[(df['ultrasonic'] < 0) | (df['ultrasonic'] > 400), 'ultrasonic'] = np.nan

    essential = ['temperature', 'humidity', 'dust', 'mq135']
    df.dropna(subset=essential, inplace=True)
    df = df[(df['temperature'] > 0) & (df['humidity'] > 0)]
    df = df[(df['dust'] > 0) & (df['mq135'] > 0)]

    df['humidifier_relay'] = (df['humidity'] < 40).astype(int)

    print(f"[INFO] Loaded {len(df)} valid records after cleaning.")
    print(f"       Date range: {df['timestamp'].min()}  to  {df['timestamp'].max()}")
    return df

# ------------------------------------------------------------
# 2. COMPUTE SYNTHETIC AQI (TARGET VARIABLE)
# ------------------------------------------------------------
def compute_aqi(df):
    dust_factor = 0.1
    mq135_factor = 0.05
    temp_penalty = 2 * np.maximum(df['temperature'] - 25, 0)
    humidity_penalty = 1 * np.maximum(50 - df['humidity'], 0)

    aqi = (df['dust'] * dust_factor +
           df['mq135'] * mq135_factor +
           temp_penalty +
           humidity_penalty +
           np.random.normal(0, 5, len(df)))
    aqi = np.clip(aqi, 0, 300).round().astype(int)
    return aqi

# ------------------------------------------------------------
# 3. FEATURE ENGINEERING (NO GLOBAL DROPNA)
# ------------------------------------------------------------
def create_features(df):
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

    df = df.sort_values('timestamp')
    for col in ['dust', 'mq135', 'temperature', 'humidity']:
        df[f'{col}_1h_avg'] = df[col].rolling(6, min_periods=1).mean()

    df['dust_mq135'] = df['dust'] * df['mq135'] / 1000
    df['temp_humidity'] = df['temperature'] * df['humidity'] / 100

    df = df.reset_index(drop=True)
    return df

# ------------------------------------------------------------
# 4. TRAIN DEEP‑FOREST STYLE MODEL
# ------------------------------------------------------------
def train_model(df, target_col='aqi'):
    exclude = ['timestamp', target_col, 'pir', 'ultrasonic', 'humidifier_relay']
    feature_cols = [c for c in df.columns if c not in exclude]

    X = df[feature_cols]
    y = df[target_col]

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print("\n[ML MODEL] Random Forest (deep trees) Performance:")
    print(f"  Mean Absolute Error (AQI): {mae:.2f}")
    print(f"  R² Score: {r2:.3f}")

    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\nTop 5 important features:")
    print(importance.head(5).to_string(index=False))

    return model, scaler, feature_cols

# ------------------------------------------------------------
# 5. WEEKLY REPORT GENERATION (FIXED: FILENAME + TIMEZONE)
# ------------------------------------------------------------
def generate_weekly_report(df, model, scaler, feature_cols, output_prefix='weekly_report'):
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Find the latest complete week (Monday–Sunday)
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
        week_df = df.iloc[-7*24*6:].copy()
        week_start = week_df['timestamp'].min()
        week_end = week_df['timestamp'].max()

    # ---------- SAFE DATE STRINGS FOR FILENAME ----------
    start_str = pd.to_datetime(week_start).strftime("%Y-%m-%d")
    end_str   = pd.to_datetime(week_end).strftime("%Y-%m-%d")

    print(f"\n[REPORT] Generating report for week: {start_str} to {end_str}")

    # Predict AQI
    X_week = week_df[feature_cols]
    X_week_scaled = scaler.transform(X_week)
    week_df['predicted_aqi'] = model.predict(X_week_scaled)

    # Safety alerts (customise thresholds)
    week_df['gas_leak_alert'] = (week_df['mq135'] > 800).astype(int)
    week_df['dust_alert'] = (week_df['dust'] > 600).astype(int)
    week_df['occupancy'] = (week_df['pir'] == 1) & (week_df['ultrasonic'] < 150)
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
        gas_alert_events=('gas_leak_alert', 'sum'),
        dust_alert_events=('dust_alert', 'sum'),
        occupancy_hours=('occupancy', lambda x: x.sum() / 6),
        humidifier_on_hours=('humidifier_relay', lambda x: x.sum() / 6)
    ).round(1)

    daily_stats['aqi_category'] = pd.cut(daily_stats['avg_aqi'],
                                         bins=[0, 50, 100, 150, 200, 300],
                                         labels=['Good', 'Moderate', 'Unhealthy (Sensitive)',
                                                 'Unhealthy', 'Very Unhealthy'])

    # ------------------- PLOTS -------------------
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: AQI trend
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
    colors = ['green' if x == 'Good' else 'orange' if x == 'Moderate' else 'red'
              for x in daily_stats['aqi_category']]
    ax.bar(days, daily_stats['avg_aqi'], color=colors)
    ax.set_title('Daily Average AQI')
    ax.set_xlabel('Date')
    ax.set_ylabel('AQI')
    ax.tick_params(axis='x', rotation=45)

    # Plot 3: Key sensor readings
    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1, = ax.plot(week_df['timestamp'], week_df['dust'], 'b-', alpha=0.7, label='Dust')
    l2, = ax.plot(week_df['timestamp'], week_df['mq135']/10, 'g-', alpha=0.7, label='MQ135/10')
    l3, = ax2.plot(week_df['timestamp'], week_df['temperature'], 'r-', alpha=0.7, label='Temperature')
    ax.set_xlabel('Time')
    ax.set_ylabel('Dust / MQ135')
    ax2.set_ylabel('Temperature (°C)')
    ax.legend([l1, l2, l3], ['Dust', 'MQ135/10', 'Temperature'], loc='upper left')
    ax.set_title('Key Sensor Readings')

    # Plot 4: Gas alert heatmap
    ax = axes[1, 1]
    week_df['hour'] = week_df['timestamp'].dt.hour
    week_df['day_name'] = week_df['timestamp'].dt.day_name()
    alert_pivot = week_df.pivot_table(index='day_name', columns='hour',
                                      values='gas_leak_alert', aggfunc='sum')
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    alert_pivot = alert_pivot.reindex(day_order)
    sns.heatmap(alert_pivot, cmap='Reds', ax=ax, cbar_kws={'label': 'Gas leak alerts'})
    ax.set_title('Gas Leak Alerts by Hour / Day')

    plt.tight_layout()
    plot_file = f"{output_prefix}_plots.png"
    plt.savefig(plot_file, dpi=150)
    print(f"[REPORT] Plots saved to {plot_file}")

    # ------------------- EXCEL REPORT (FIX: REMOVE TIMEZONE) -------------------
    # Convert timezone-aware timestamps to naive for Excel compatibility
    week_df['timestamp'] = week_df['timestamp'].dt.tz_localize(None)

    report_file = f"{output_prefix}_{start_str}_to_{end_str}.xlsx"
    with pd.ExcelWriter(report_file, engine='openpyxl') as writer:
        daily_stats.to_excel(writer, sheet_name='Daily Summary')
        week_df[['timestamp', 'dust', 'temperature', 'humidity', 'mq135',
                 'pir', 'ultrasonic', 'predicted_aqi', 'gas_leak_alert',
                 'dust_alert', 'occupancy', 'humidifier_active']].to_excel(
            writer, sheet_name='Hourly Data', index=False)

    print(f"[REPORT] Excel report saved to {report_file}")

    print("\n========== WEEKLY AIR QUALITY SUMMARY ==========")
    print(daily_stats.to_string())
    print("================================================\n")

    return daily_stats, week_df

# ------------------------------------------------------------
# 6. MAIN PIPELINE
# ------------------------------------------------------------
def main():
    print("="*60)
    print("   Smart Air Quality and Safety System")
    print("   ML Model (Deep Forest Ensemble) + Weekly Reporting")
    print("   Using real sensor data: feeds (1).csv")
    print("="*60)

    df = load_and_clean_sensor_data('feeds (1).csv')
    df['aqi'] = compute_aqi(df)
    df = create_features(df)

    model, scaler, feature_cols = train_model(df)
    generate_weekly_report(df, model, scaler, feature_cols)

    print("\n[SUCCESS] System completed. Check the generated report files.\n")

if __name__ == "__main__":
    main()




    