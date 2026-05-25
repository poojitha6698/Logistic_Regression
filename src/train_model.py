import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from data_preprocessing import preprocess_data
from feature_engineering import feature_engineering

# Load dataset
df = preprocess_data('data/bank.csv')

# Feature engineering
X, y = feature_engineering(df)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Create models directory
os.makedirs('models', exist_ok=True)

# Save model
joblib.dump(model, 'models/logistic_model.pkl')

print("Model Saved Successfully")