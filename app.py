import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hide TensorFlow warnings

import pandas as pd
import tensorflow as tf
from flask import Flask, request, render_template_string

app = Flask(__name__)

# ------------------------------
# Load Model and Data
# ------------------------------
df = pd.read_csv("housing_data.csv")
df["Price_per_SqFt"] = df["Price"] / df["Square Footage"]
df["Age"] = 2025 - df["Year Built"]

model = tf.keras.models.load_model("house_price_model.h5")
print("✅ Model loaded successfully — ready for predictions!")

# ------------------------------
# HTML Templates (Stylish Version)
# ------------------------------

home_page = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>🏠 AI Housing Price Predictor</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');

    body {
      margin: 0;
      font-family: 'Poppins', sans-serif;
      background: linear-gradient(-45deg, #141E30, #243B55, #0F2027, #203A43);
      background-size: 400% 400%;
      animation: gradientShift 15s ease infinite;
      color: #fff;
      display: flex;
      justify-content: center;
      align-items: center;
      height: 100vh;
      overflow: hidden;
    }

    @keyframes gradientShift {
      0% { background-position: 0% 50%; }
      50% { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
    }

    .card {
      background: rgba(255, 255, 255, 0.08);
      backdrop-filter: blur(20px);
      border-radius: 20px;
      padding: 40px 50px;
      width: 420px;
      box-shadow: 0 0 25px rgba(0, 191, 166, 0.3);
      text-align: center;
      transform-style: preserve-3d;
      animation: floatCard 6s ease-in-out infinite;
    }

    @keyframes floatCard {
      0%, 100% { transform: translateY(0px); }
      50% { transform: translateY(-15px); }
    }

    h1 {
      font-size: 1.9rem;
      margin-bottom: 25px;
      background: linear-gradient(90deg, #FFD700, #00BFA6);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      text-shadow: 0 0 15px rgba(255, 215, 0, 0.3);
    }

    select, input {
      width: 100%;
      padding: 12px;
      margin: 10px 0;
      border: none;
      border-radius: 12px;
      font-size: 1rem;
      background: rgba(255, 255, 255, 0.15);
      color: #fff;
      text-align: center;
      transition: all 0.3s ease;
    }

    /* 👇 Placeholder text color customization */
    input::placeholder {
      color: #FFD700; /* Golden color for placeholder */
      opacity: 0.8;
    }
    select option:first-child {
      color: #FFD700;
    }

    select option {
      color: #243B55;
      background: #fff;
    }

    select:focus, input:focus {
      outline: none;
      background: rgba(255, 255, 255, 0.25);
      box-shadow: 0 0 10px #00BFA6;
      transform: scale(1.03);
    }

    button {
      width: 100%;
      background: linear-gradient(135deg, #00BFA6, #FFD700);
      color: #141E30;
      border: none;
      border-radius: 12px;
      font-size: 1.1rem;
      font-weight: bold;
      padding: 12px;
      margin-top: 15px;
      cursor: pointer;
      box-shadow: 0 0 15px rgba(0, 191, 166, 0.3);
      transition: all 0.4s ease;
    }

    button:hover {
      transform: translateY(-4px) scale(1.05);
      background: linear-gradient(135deg, #FFD700, #00BFA6);
      color: #000;
      box-shadow: 0 0 20px rgba(255, 215, 0, 0.4);
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>🏡 AI Housing Price Predictor</h1>
    <form action="/predict" method="POST">
      <select name="city" required>
        <option value="">🏙️ Select City</option>
        <option>Mumbai</option>
        <option>Pune</option>
        <option>Delhi</option>
        <option>Bangalore</option>
        <option>Chennai</option>
        <option>Hyderabad</option>
        <option>Jaipur</option>
        <option>Kolkata</option>
        <option>Ahmedabad</option>
        <option>Surat</option>
      </select>
      <input type="number" name="sqft" placeholder="🏠 Square Footage" required>
      <input type="number" name="bedrooms" placeholder="🛏 Bedrooms" required>
      <input type="number" name="bathrooms" placeholder="🚿 Bathrooms" required>
      <input type="number" step="0.01" name="lot" placeholder="🌿 Lot Size" required>
      <input type="number" name="year" placeholder="📅 Year Built" required>
      <input type="number" name="zipcode" placeholder="📮 Zip Code" required>
      <button type="submit">🔮 Predict Price</button>
    </form>
  </div>
</body>
</html>
"""

# ------------------------------
# Result Page
# ------------------------------
result_page = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>💰 Prediction Result</title>
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600&display=swap');
    body {
      font-family: 'Poppins', sans-serif;
      background: linear-gradient(-45deg, #0F2027, #203A43, #2C5364);
      background-size: 400% 400%;
      animation: gradientShift 12s ease infinite;
      color: #fff;
      text-align: center;
      height: 100vh;
      display: flex;
      justify-content: center;
      align-items: center;
      flex-direction: column;
    }

    @keyframes gradientShift {
      0% { background-position: 0% 50%; }
      50% { background-position: 100% 50%; }
      100% { background-position: 0% 50%; }
    }

    .result-box {
      background: rgba(255,255,255,0.1);
      backdrop-filter: blur(25px);
      padding: 50px 60px;
      border-radius: 25px;
      box-shadow: 0 0 30px rgba(0, 191, 166, 0.3);
      animation: popIn 1s ease;
      transform-style: preserve-3d;
    }

    @keyframes popIn {
      from { opacity: 0; transform: scale(0.8); }
      to { opacity: 1; transform: scale(1); }
    }

    h1 {
      font-size: 2rem;
      background: linear-gradient(90deg, #FFD700, #00BFA6);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin-bottom: 20px;
    }

    h2 {
      font-size: 2.5rem;
      color: #FFD700;
      text-shadow: 0 0 20px rgba(255,215,0,0.4);
      margin: 10px 0;
    }

    p {
      color: #ddd;
      font-size: 1.1rem;
      margin-bottom: 25px;
    }

    a {
      text-decoration: none;
      background: linear-gradient(135deg, #00BFA6, #FFD700);
      color: #141E30;
      padding: 12px 30px;
      border-radius: 12px;
      font-weight: bold;
      box-shadow: 0 0 15px rgba(0,191,166,0.4);
      transition: all 0.3s ease;
    }

    a:hover {
      background: linear-gradient(135deg, #FFD700, #00BFA6);
      transform: scale(1.05);
      box-shadow: 0 0 25px rgba(255,215,0,0.5);
    }
  </style>
</head>
<body>
  <div class="result-box">
    <h1>💰 Predicted Market Value</h1>
    <h2>₹{{ "{:,.2f}".format(prediction) }}</h2>
    <p>The estimated house price in <b>{{ city }}</b> is approximately <b>₹{{ "{:,.2f}".format(prediction) }}</b>.</p>
    <a href="/">🔙 Predict Again</a>
  </div>
</body>
</html>
"""

# ------------------------------
# Flask Routes
# ------------------------------
@app.route("/")
def home():
    return render_template_string(home_page)

@app.route("/predict", methods=["POST"])
def predict():
    city = request.form["city"]
    sqft = float(request.form["sqft"])
    bedrooms = int(request.form["bedrooms"])
    bathrooms = int(request.form["bathrooms"])
    lot = float(request.form["lot"])
    year = int(request.form["year"])
    zipcode = int(request.form["zipcode"])

    age = 2025 - year
    price_per_sqft = sqft * 6

    input_data = pd.DataFrame([{
        "Square Footage": sqft,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Lot Size": lot,
        "Year Built": year,
        "Zip Code": zipcode,
        "Price_per_SqFt": price_per_sqft,
        "Age": age
    }])

    prediction = float(model.predict(input_data, verbose=0)[0][0])
    return render_template_string(result_page, prediction=prediction, city=city)

if __name__ == "__main__":
    print("🌐 Flask app running at: http://127.0.0.1:5000")
    app.run(debug=True)
