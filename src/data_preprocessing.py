import pandas as pd

# Load dataset
df = pd.read_csv("data/car_data.csv")
print("Initial Data Shape:", df.shape)

# Extract company and model name
df['company'] = df['name'].apply(lambda x: x.split()[0])
df['model_name'] = df['name'].apply(lambda x: ' '.join(x.split()[1:3]))
df.drop(['name'], axis=1, inplace=True)

# Feature engineering
df['car_age'] = 2025 - df['year']
df.drop(['year'], axis=1, inplace=True)

# Drop duplicates and missing values
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# One-hot encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Save cleaned data
df.to_csv("data/cleaned_car_data.csv", index=False)
print("✅ Data cleaned and saved as 'cleaned_car_data.csv'")
print("Final Columns:", list(df.columns))
