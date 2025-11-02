# app.py
from flask import Flask, render_template, request
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model and scaler
model_path = os.path.join('model', 'model.pkl')
scaler_path = os.path.join('model', 'scaler.pkl')

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        lot_area = float(request.form['lot_area'])
        overall_qual = float(request.form['overall_qual'])
        year_built = float(request.form['year_built'])
        total_bsmt = float(request.form['total_bsmt'])
        gr_liv = float(request.form['gr_liv'])
        full_bath = float(request.form['full_bath'])
        bedrooms = float(request.form['bedrooms'])
        garage = float(request.form['garage'])

        # Prepare input
        features = np.array([[lot_area, overall_qual, year_built,
                              total_bsmt, gr_liv, full_bath, bedrooms, garage]])
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]
        return render_template('result.html', prediction=round(prediction, 2))

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
