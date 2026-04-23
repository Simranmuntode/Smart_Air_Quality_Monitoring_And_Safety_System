import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Number of hours (~7 days)
rows = 168

start = datetime.now() - timedelta(hours=rows)

timestamps = [start + timedelta(hours=i) for i in range(rows)]

np.random.seed(42)

# Generate realistic sensor values
temperature = np.random.normal(26, 2, rows)           # °C
humidity = np.random.normal(55, 8, rows)              # %
mq6 = np.random.normal(120, 20, rows)                 # Gas sensor
aqi_base = 110 + np.sin(np.arange(rows)/10)*25
aqi_noise = np.random.normal(0, 12, rows)
aqi = np.clip(aqi_base + aqi_noise, 50, 250)

df = pd.DataFrame({
    "created_at": timestamps,
    "field1": temperature.round(2),
    "field2": humidity.round(2),
    "field3": mq6.round(1),
    "field4": aqi.round(0)
})

df.to_csv("dummy_air_quality.csv", index=False)

print("✅ dummy_air_quality.csv created!")
