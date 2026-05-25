import joblib
import numpy as np

model = joblib.load('models/logistic_model.pkl')

sample = np.array([[30,0,1,1,0,2000,1,0,0,5,8,300,1,-1,0,0]])

prediction = model.predict(sample)

print(prediction)