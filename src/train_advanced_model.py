import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# ✅ Load dataset
df = pd.read_csv("data/car_data.csv")
print("Initial Columns:", df.columns.tolist())

# ✅ Extract car company from the 'name' column
df["company"] = df["name"].apply(lambda x: x.split(" ")[0])

# ✅ Clean company names (standardize capitalization)
df["company"] = df["company"].str.title()

# ✅ Create a new feature: Car Age
df["car_age"] = 2025 - df["year"]

# ✅ Drop unnecessary columns
df.drop(["name", "year"], axis=1, inplace=True)

# ✅ One-Hot Encode categorical columns
df = pd.get_dummies(df, columns=["fuel", "seller_type", "transmission", "owner", "company"], drop_first=True)

# ✅ Split data into features & target
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# ✅ Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ✅ Evaluate model
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# ✅ Save trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/car_price_model.pkl")

print("\n✅ Model trained and saved successfully as 'models/car_price_model.pkl'!")
