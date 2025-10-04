import os
import pandas as pd

# إنشاء فولدر data لو مش موجود
os.makedirs("data", exist_ok=True)

# بيانات وهمية
data = {
    "koi_disposition": ["CONFIRMED", "CANDIDATE", "FALSE POSITIVE", "CONFIRMED", "CANDIDATE"],
    "koi_period": [365.25, 120.5, 50.1, 240.0, 90.2],
    "koi_prad": [1.0, 0.8, 1.2, 1.1, 0.9],
    "koi_smass": [1.05, 0.95, 0.90, 1.10, 0.98],
    "koi_srad": [1.0, 0.9, 1.1, 1.05, 0.95],
    "koi_teq": [288, 400, 600, 300, 350],
    "koi_insol": [1360, 900, 1800, 1500, 1200]
}

df = pd.DataFrame(data)

# حفظ الملف باسم confirmed_planets.csv
df.to_csv("data/confirmed_planets.csv", index=False)

print("✅ CSV وهمي جاهز في data/confirmed_planets.csv")
