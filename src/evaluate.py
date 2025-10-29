import pandas as pd
import joblib
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv('data/housing.csv')

# Load model
model = joblib.load('model.joblib')

# Features & target
X = data[['area', 'bedrooms', 'age']]
y = data['price']

# Predictions
predictions = model.predict(X)
mse = mean_squared_error(y, predictions)
print(f"✅ Model Evaluation Completed! MSE: {mse}")
