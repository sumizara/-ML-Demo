import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Simple data
X = np.array([1,2,3,4,5]).reshape(-1,1)
y = np.array([2,4,6,8,10])

model = LinearRegression()
model.fit(X, y)

pred = model.predict([[6]])
print(f"Prediction for 6: {pred[0]:.2f}")

plt.scatter(X, y)
plt.plot(X, model.predict(X), color='red')
plt.title("Linear Regression Demo")
plt.show()
