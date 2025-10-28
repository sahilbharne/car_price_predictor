import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import os

# Load the cleaned dataset
df = pd.read_csv("data/cleaned_car_data.csv")
print("✅ Cleaned Data Loaded!")
print("Columns:", list(df.columns))

# Define features (X) and target (y)
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the Random Forest Regressor
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"✅ Model Trained Successfully!")
print(f"🔹 R² Score: {r2:.3f}")
print(f"🔹 Mean Absolute Error: ₹{mae:,.2f}")

# Save the model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/car_price_model.pkl")
print("💾 Model saved as 'models/car_price_model.pkl'")
