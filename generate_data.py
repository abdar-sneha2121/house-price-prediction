# generate_data.py
import pandas as pd
import random

# Define lists for random sampling
cities = [
    ("Mumbai", "MH", 400001),
    ("Pune", "MH", 411001),
    ("Delhi", "DL", 110001),
    ("Bangalore", "KA", 560001),
    ("Chennai", "TN", 600001),
    ("Hyderabad", "TS", 500001),
    ("Jaipur", "RJ", 302001),
    ("Kolkata", "WB", 700001),
    ("Ahmedabad", "GJ", 380001),
    ("Surat", "GJ", 395001)
]
conditions = ["Excellent", "Good", "Average"]

# Generate 300 records
records = []
for i in range(1, 301):
    city, state, zip_code = random.choice(cities)
    sqft = random.randint(800, 2500)
    bedrooms = random.randint(1, 5)
    bathrooms = random.randint(1, 3)
    lot_size = round(random.uniform(0.02, 0.15), 2)
    year_built = random.randint(1990, 2024)
    condition = random.choice(conditions)
    
    # Base price logic depending on city and sqft
    base_price = sqft * random.randint(4000, 9000)
    if condition == "Excellent":
        price = base_price * 1.1
    elif condition == "Good":
        price = base_price
    else:
        price = base_price * 0.9

    records.append([
        i, city, state, zip_code, sqft, bedrooms, bathrooms,
        lot_size, year_built, condition, int(price)
    ])

# Create DataFrame
columns = [
    "Property ID", "City", "State", "Zip Code", "Square Footage",
    "Bedrooms", "Bathrooms", "Lot Size", "Year Built", "Condition", "Price"
]
df = pd.DataFrame(records, columns=columns)

# Save to CSV
df.to_csv("housing_data.csv", index=False)
print("✅ 300-record housing_data.csv created successfully!")
