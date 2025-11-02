# src/train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,  mean_absolute_error, mean_squared_error
import joblib
import os

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'house_prices_large.csv')
df = pd.read_csv(data_path)

# Drop missing values
df = df.dropna()
df = df.drop(columns=['Id'])

# Select features
features = ['LotArea', 'OverallQual', 'YearBuilt', 'TotalBsmtSF',
            'GrLivArea', 'FullBath', 'BedroomAbvGr', 'GarageCars']
X = df[features]
y = df['SalePrice']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# Evaluate accuracy
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("📊 Model Evaluation Metrics:")
print(f"R² Score       : {r2:.4f}")
print(f"MAE (Error)    : {mae:.2f}")
print(f"RMSE (Error)   : {rmse:.2f}")

# Save model and scaler
os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'model'), exist_ok=True)
joblib.dump(model, os.path.join(os.path.dirname(__file__), '..', 'model', 'model.pkl'))
joblib.dump(scaler, os.path.join(os.path.dirname(__file__), '..', 'model', 'scaler.pkl'))

print("✅ Model and scaler saved successfully!")
