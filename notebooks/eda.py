import pandas as pd

# Load the dataset
df = pd.read_csv("data/bank-full.csv", sep=";")

# Display basic information
print("Dataset Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst 5 Rows:")
print(df.head())

# Calculate subscription rate
subscription_rate = (df["y"] == "yes").mean() * 100
print(f"\nPercentage of customers who subscribed: {subscription_rate:.2f}%")