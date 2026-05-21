import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

zones = ["CHN-N", "CHN-S", "CHN-E", "CHN-W", "CHN-C"]
zone_names = {
    "CHN-N": "Chennai North",
    "CHN-S": "Chennai South",
    "CHN-E": "Chennai East",
    "CHN-W": "Chennai West",
    "CHN-C": "Chennai Central"
}
consumer_types = ["Domestic", "Commercial", "Industrial", "Agricultural"]

rows = []

for meter_num in range(500):
    zone = random.choice(zones)
    consumer = random.choice(consumer_types)
    
    for month in range(1, 13):
        base = random.uniform(100, 800)
        
        # inject theft in some meters
        is_theft = 1 if meter_num < 75 and month >= 6 else 0
        if is_theft:
            base = base * 0.2
        
        rows.append({
            "meter_id": f"TN{zone}{meter_num:05d}",
            "zone_id": zone,
            "zone_name": zone_names[zone],
            "consumer_type": consumer,
            "reading_year": 2024,
            "reading_month": month,
            "units_consumed_kwh": round(base, 2),
            "billing_amount_inr": round(base * 4.5, 2),
            "meter_status": "Active",
            "latitude": round(random.uniform(12.9, 13.2), 6),
            "longitude": round(random.uniform(80.1, 80.3), 6),
            "is_theft": is_theft
        })

df = pd.DataFrame(rows)

out_path = os.path.expanduser("~/energy_theft_detection/data/raw_csv/tangedco_meter_readings.csv")
df.to_csv(out_path, index=False)

print(f"Done! Total rows created : {len(df)}")
print(f"Total meters            : 500")
print(f"Months covered          : 12")
print(f"Theft-injected meters   : 75")
