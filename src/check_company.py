import pandas as pd

df = pd.read_csv("data/car_data.csv")  # ✅ correct filename
print(list(df.columns))
