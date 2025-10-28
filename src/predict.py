import joblib
import pandas as pd

# Load the model
model = joblib.load("models/car_price_model.pkl")
print("✅ Model loaded successfully!")

# Get all company columns from model
company_columns = [col for col in model.feature_names_in_ if "company" in col]

# -------------------------------
# Take user inputs
# -------------------------------
company = input("Enter company name (e.g., Maruti, Hyundai, BMW): ").strip().capitalize()
year = int(input("Enter manufacturing year: "))
km_driven = int(input("Enter kilometers driven: "))
fuel = input("Enter fuel type (Petrol/Diesel/CNG/LPG/Electric): ").capitalize()
seller_type = input("Enter seller type (Dealer/Individual/Trustmark Dealer): ").capitalize()
transmission = input("Enter transmission type (Manual/Automatic): ").capitalize()
owner = input("Enter owner type (First Owner/Second Owner/Third Owner): ").title()

# -------------------------------
# Prepare DataFrame
# -------------------------------
data = {
    'year': [year],
    'km_driven': [km_driven],
    'fuel_' + fuel: [1],
    'seller_type_' + seller_type: [1],
    'transmission_' + transmission: [1],
    'owner_' + owner: [1],
}

# Add all company columns (one-hot)
for col in company_columns:
    data[col] = [1 if col == f"company_{company}" else 0]

# Create DataFrame
X_input = pd.DataFrame(data)

# Add any missing columns (set to 0)
for col in model.feature_names_in_:
    if col not in X_input.columns:
        X_input[col] = 0

# Reorder columns to match model
X_input = X_input[model.feature_names_in_]

print("\n🔍 Input Data:\n", X_input)
predicted_price = model.predict(X_input)[0]
print(f"\n💰 Predicted Selling Price: ₹{predicted_price:,.2f}")
