import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ---------- Helper: 12‑hour format ----------
def hour_to_12h(hour):
    if hour == 0:
        return "12 AM"
    elif hour < 12:
        return f"{hour} AM"
    elif hour == 12:
        return "12 PM"
    else:
        return f"{hour-12} PM"

# ---------- 1. Load monthly data ----------
try:
    df = pd.read_csv('synthetic_air_quality_month.csv', parse_dates=['timestamp'])
except FileNotFoundError:
    try:
        df = pd.read_csv('synthetic_air_quality.csv', parse_dates=['timestamp'])
    except:
        print("No data file found. Exiting.")
        exit()

df = df.sort_values('timestamp').reset_index(drop=True)
print(f"Loaded {len(df)} records ({len(df)//60//24:.0f} days).")

# ---------- 2. Compute Air Quality Score (0–100) ----------
def aqi_score(row):
    mq6_s = np.clip((row['mq6'] - 300) / (1500 - 300) * 100, 0, 100)
    mq135_s = np.clip((row['mq135'] - 50) / (600 - 50) * 100, 0, 100)
    dust_s = np.clip((row['dust'] - 20) / (800 - 20) * 100, 0, 100)
    return (mq6_s + mq135_s + dust_s) / 3

df['aqi'] = df.apply(aqi_score, axis=1).round(1)

# ---------- 3. Statistics ----------
overall_avg = df['aqi'].mean().round(1)
overall_min = df['aqi'].min().round(1)
overall_max = df['aqi'].max().round(1)

# Daily
df['date'] = df['timestamp'].dt.date
daily_avg = df.groupby('date')['aqi'].mean().reset_index()
best_day = daily_avg.loc[daily_avg['aqi'].idxmin()]
worst_day = daily_avg.loc[daily_avg['aqi'].idxmax()]

# Weekly
df['week'] = df['timestamp'].dt.isocalendar().week
df['year'] = df['timestamp'].dt.year
weekly_avg = df.groupby(['year', 'week'])['aqi'].mean().reset_index()
weekly_avg['label'] = weekly_avg.apply(lambda r: f"Week {r['week']}", axis=1)
best_week = weekly_avg.loc[weekly_avg['aqi'].idxmin()]
worst_week = weekly_avg.loc[weekly_avg['aqi'].idxmax()]

# Hourly
hourly_avg = df.groupby(df['timestamp'].dt.hour)['aqi'].mean().reset_index()
best_hour = int(hourly_avg.loc[hourly_avg['aqi'].idxmin(), 'timestamp'])
worst_hour = int(hourly_avg.loc[hourly_avg['aqi'].idxmax(), 'timestamp'])
best_hour_aqi = hourly_avg.loc[hourly_avg['timestamp'] == best_hour, 'aqi'].iloc[0]
worst_hour_aqi = hourly_avg.loc[hourly_avg['timestamp'] == worst_hour, 'aqi'].iloc[0]

# Anomalies (threshold exceedances)
anomalies = df[(df['mq6'] > 1000) | (df['dust'] > 400) | (df['mq135'] > 400)].copy()
anomalies = anomalies.sort_values('timestamp', ascending=False).head(15)

# ---------- 4. Machine Learning (1‑hour ahead forecast) ----------
df['hour'] = df['timestamp'].dt.hour
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

for lag in [1, 2, 3]:
    df[f'mq6_lag_{lag}h'] = df['mq6'].shift(lag * 60)
    df[f'mq135_lag_{lag}h'] = df['mq135'].shift(lag * 60)
    df[f'dust_lag_{lag}h'] = df['dust'].shift(lag * 60)

df['target_aqi'] = df['aqi'].shift(-60)
df_model = df.dropna().reset_index(drop=True)

feature_cols = ['temp', 'humidity', 'mq6', 'mq135', 'dust',
                'hour_sin', 'hour_cos',
                'mq6_lag_1h', 'mq6_lag_2h', 'mq6_lag_3h',
                'mq135_lag_1h', 'dust_lag_1h']

X = df_model[feature_cols]
y = df_model['target_aqi']

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mae = round(mean_absolute_error(y_test, y_pred), 2)

last_idx = df_model.index[-1]
last_features = df_model.loc[last_idx, feature_cols].values.reshape(1, -1)
forecast_aqi = round(model.predict(last_features)[0], 1)
next_time = df_model.loc[last_idx, 'timestamp'] + pd.Timedelta(hours=1)

# ---------- 5. Generate plots ----------
def fig_to_uri(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

# Plot 1: AQI history
fig1, ax1 = plt.subplots(figsize=(12, 4))
ax1.plot(df['timestamp'], df['aqi'], color='#3498db', linewidth=0.8, alpha=0.7)
ax1.fill_between(df['timestamp'], 0, df['aqi'], color='#3498db', alpha=0.1)
ax1.set_title('Air Quality Index – Full Month', fontweight='bold')
ax1.set_ylabel('AQI (0-100)')
ax1.grid(True, alpha=0.2)
aqi_plot = fig_to_uri(fig1)
plt.close(fig1)

# Plot 2: Sensor breakdown
fig2, (axa, axb, axc) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
axa.plot(df['timestamp'], df['mq6'], color='#e74c3c', linewidth=0.8)
axa.set_title('MQ6 (Gas)', fontweight='bold')
axa.grid(True, alpha=0.2)
axb.plot(df['timestamp'], df['mq135'], color='#f39c12', linewidth=0.8)
axb.set_title('MQ135 (Air Quality)', fontweight='bold')
axb.grid(True, alpha=0.2)
axc.plot(df['timestamp'], df['dust'], color='#2c3e50', linewidth=0.8)
axc.set_title('Dust (µg/m³)', fontweight='bold')
axc.set_xlabel('Timestamp')
axc.grid(True, alpha=0.2)
plt.xticks(rotation=45)
plt.tight_layout()
sensor_plot = fig_to_uri(fig2)
plt.close(fig2)

# Plot 3: Weekly trend (if enough weeks)
if len(weekly_avg) > 1:
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    ax3.plot(range(len(weekly_avg)), weekly_avg['aqi'], marker='o', color='#9b59b6')
    ax3.set_xticks(range(len(weekly_avg)))
    ax3.set_xticklabels(weekly_avg['label'], rotation=45, ha='right')
    ax3.set_ylabel('Average AQI')
    ax3.set_title('Weekly Average Air Quality', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    weekly_plot = fig_to_uri(fig3)
    plt.close(fig3)
else:
    weekly_plot = None

# Plot 4: Hourly bar chart
fig4, ax4 = plt.subplots(figsize=(10, 4))
hours = hourly_avg['timestamp'].values
aqi_hourly = hourly_avg['aqi'].values
colors = ['#2ecc71' if aqi < 30 else '#f1c40f' if aqi < 55 else '#e67e22' for aqi in aqi_hourly]
ax4.bar(hours, aqi_hourly, color=colors, edgecolor='white')
ax4.set_xlabel('Hour of Day')
ax4.set_ylabel('Average AQI')
ax4.set_title('Pollution by Hour', fontweight='bold')
ax4.set_xticks(hours[::2])
ax4.grid(axis='y', alpha=0.3)
hourly_plot = fig_to_uri(fig4)
plt.close(fig4)

# ---------- 6. Forecast status ----------
def get_status(score):
    if score < 30:
        return "#2ecc71", "Excellent"
    elif score < 55:
        return "#f1c40f", "Good"
    elif score < 75:
        return "#e67e22", "Moderate"
    else:
        return "#e74c3c", "Poor"

color, status = get_status(forecast_aqi)

# ---------- 7. Anomaly table rows ----------
anomaly_rows = ""
for _, row in anomalies.iterrows():
    ts = row['timestamp']
    anomaly_rows += f"<tr><td>{ts.date()} {ts.strftime('%I:%M %p')}</td><td>{row['mq6']}</td><td>{row['mq135']}</td><td>{row['dust']}</td></tr>"

# ---------- 8. HTML report ----------
html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Monthly Air Quality Report</title>
    <style>
        body {{
            background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
            font-family: 'Inter', Arial, sans-serif;
            margin: 0;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 30px;
            padding: 40px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        }}
        h1 {{
            font-size: 2.5rem;
            color: #2c3e50;
            text-align: center;
        }}
        .subhead {{
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 40px;
        }}
        .forecast {{
            background: {color};
            color: white;
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            margin-bottom: 40px;
        }}
        .forecast .value {{
            font-size: 5rem;
            font-weight: 800;
            line-height: 1;
        }}
        .forecast .status {{
            font-size: 2rem;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .grid-3 {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        .card {{
            background: #f8fafc;
            border-radius: 15px;
            padding: 20px;
            text-align: center;
        }}
        .card .label {{
            color: #64748b;
            font-size: 0.9rem;
            text-transform: uppercase;
        }}
        .card .number {{
            font-size: 2rem;
            font-weight: 700;
            color: #0f172a;
        }}
        .plot {{
            margin: 40px 0;
            text-align: center;
        }}
        .plot img {{
            max-width: 100%;
            border-radius: 15px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        th {{
            background: #f1f5f9;
            padding: 12px;
            text-align: left;
        }}
        td {{
            padding: 12px;
            border-bottom: 1px solid #e2e8f0;
        }}
        .anomaly th {{
            background: #fee2e2;
            color: #991b1b;
        }}
        .footer {{
            text-align: center;
            color: #94a3b8;
            margin-top: 60px;
            border-top: 1px solid #e2e8f0;
            padding-top: 20px;
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>🌬️ Monthly Air Quality Report</h1>
    <div class="subhead">Comprehensive analysis of {len(df)//60//24:.0f} days of sensor data</div>

    <!-- Forecast -->
    <div class="forecast">
        <div style="opacity:0.9;">Next Hour Forecast</div>
        <div class="value">{forecast_aqi}</div>
        <div class="status">{status}</div>
        <p>Expected at {next_time.strftime('%I:%M %p, %b %d')}</p>
    </div>

    <!-- Key Stats -->
    <div class="grid-3">
        <div class="card">
            <div class="label">Average AQI</div>
            <div class="number">{overall_avg}</div>
            <div>({overall_min} – {overall_max})</div>
        </div>
        <div class="card">
            <div class="label">Best Day</div>
            <div class="number">{best_day['aqi']:.1f}</div>
            <div>{best_day['date']}</div>
        </div>
        <div class="card">
            <div class="label">Worst Day</div>
            <div class="number" style="color:#e74c3c;">{worst_day['aqi']:.1f}</div>
            <div>{worst_day['date']}</div>
        </div>
        <div class="card">
            <div class="label">Model Accuracy</div>
            <div class="number">{mae}</div>
            <div>MAE (AQI)</div>
        </div>
    </div>

    <!-- Hourly peaks -->
    <div style="margin-bottom:40px;">
        <h3>⏰ Best & Worst Hours</h3>
        <table>
            <tr><th>Metric</th><th>Time</th><th>Avg AQI</th></tr>
            <tr><td>Cleanest</td><td>{hour_to_12h(best_hour)}</td><td>{best_hour_aqi:.1f}</td></tr>
            <tr><td>Most polluted</td><td>{hour_to_12h(worst_hour)}</td><td>{worst_hour_aqi:.1f}</td></tr>
        </table>
    </div>

    <!-- Anomalies -->
    <div style="margin-bottom:40px;">
        <h3 style="color:#c0392b;">🚨 Recent Anomalies</h3>
        <table class="anomaly">
            <thead><tr><th>Timestamp</th><th>MQ6</th><th>MQ135</th><th>Dust</th></tr></thead>
            <tbody>{anomaly_rows if anomaly_rows else '<tr><td colspan="4">None</td></tr>'}</tbody>
        </table>
    </div>

    <!-- Plots -->
    <div class="plot">
        <h3>📈 AQI History</h3>
        <img src="data:image/png;base64,{aqi_plot}">
    </div>
    <div class="plot">
        <h3>📊 Sensor Breakdown</h3>
        <img src="data:image/png;base64,{sensor_plot}">
    </div>
    {f'''
    <div class="plot">
        <h3>📆 Weekly Trend</h3>
        <img src="data:image/png;base64,{weekly_plot}">
    </div>
    ''' if weekly_plot else ''}
    <div class="plot">
        <h3>⏲️ Hourly Pollution</h3>
        <img src="data:image/png;base64,{hourly_plot}">
    </div>

    <div class="footer">
        Generated on {pd.Timestamp.now().strftime('%Y-%m-%d %I:%M %p')}
    </div>
</div>
</body>
</html>
"""

with open('monthly_report.html', 'w', encoding='utf-8') as f:
    f.write(html)

print("✅ Report generated: monthly_report.html")