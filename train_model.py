# train_model.py
import pandas as pd
import tensorflow as tf

# Load dataset
df = pd.read_csv("housing_data.csv")

# Feature engineering
df["Price_per_SqFt"] = df["Price"] / df["Square Footage"]
df["Age"] = 2025 - df["Year Built"]

X = df[["Square Footage", "Bedrooms", "Bathrooms", "Lot Size",
        "Year Built", "Zip Code", "Price_per_SqFt", "Age"]]
y = df["Price"]

# Build and train model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X, y, epochs=10, verbose=1)

# Save trained model
model.save("house_price_model.h5")
print("✅ Model trained and saved successfully!")
