import pandas as pd

# Load dataset
file_path = "data/sensor_data.csv"

# Read dataset
df = pd.read_csv(file_path, sep=" ", header=None)

# Remove empty columns
df = df.dropna(axis=1)

# Assign column names
columns = ["engine_id", "cycle"]

# 3 operational settings
columns += [f"setting_{i}" for i in range(1, 4)]

# 21 sensors
columns += [f"sensor_{i}" for i in range(1, 22)]

df.columns = columns

# Display dataset
print("First 5 rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns)

print("\nDataset Shape:", df.shape)

# Calculate max cycle for each engine
max_cycle = df.groupby("engine_id")["cycle"].max().reset_index()
max_cycle.columns = ["engine_id", "max_cycle"]

# Merge with original data
df = df.merge(max_cycle, on="engine_id")

# Calculate Remaining Useful Life (RUL)
df["RUL"] = df["max_cycle"] - df["cycle"]

# Create failure label
df["failure"] = df["RUL"].apply(lambda x: 1 if x <= 30 else 0)

# Drop max_cycle column (not needed anymore)
df = df.drop("max_cycle", axis=1)

# Show results
print("\nData with Failure Label:")
print(df[["engine_id", "cycle", "RUL", "failure"]].head(10))

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Select features (X) and target (y)
feature_cols = [col for col in df.columns if "sensor" in col or "setting" in col]

X = df[feature_cols]
y = df["failure"]

print("\nFeature Columns:")
print(feature_cols)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel Training Completed ✅")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Make predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ----------- PREDICTION SYSTEM -----------

print("\n--- PREDICTION SYSTEM ---")

# Take a sample from test data
sample = X_test.iloc[0]

print("\nSample Input:")
print(sample)

# Convert to DataFrame (required for prediction)
sample_df = sample.values.reshape(1, -1)

# Predict
prediction = model.predict(sample_df)[0]

# Output result
if prediction == 1:
    print("\n🚨 ALERT: Machine likely to FAIL soon! Maintenance required.")
else:
    print("\n✅ Machine is operating normally.")

import matplotlib.pyplot as plt
import seaborn as sns

# ----------- VISUALIZATION -----------

print("\n--- GENERATING VISUALIZATIONS ---")

# 1. Sensor Trend (for one engine)
engine_1 = df[df["engine_id"] == 1]

plt.figure()
plt.plot(engine_1["cycle"], engine_1["sensor_1"])
plt.title("Sensor 1 Trend for Engine 1")
plt.xlabel("Cycle")
plt.ylabel("Sensor 1 Value")
plt.show()

# 2. Failure Distribution
plt.figure()
sns.countplot(x="failure", data=df)
plt.title("Failure vs No Failure Distribution")
plt.show()

# 3. Feature Importance
importances = model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

plt.figure(figsize=(10,6))
sns.barplot(x="importance", y="feature", data=importance_df.head(10))
plt.title("Top 10 Important Features")
plt.show()