import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
data = pd.read_csv('data/housing.csv')

# Features & target
X = data[['area', 'bedrooms', 'age']]
y = data['price']

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, 'model.joblib')
print("✅ Model trained and saved successfully!")
