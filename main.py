import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("student_data.csv")

# Features and target
X = data[['study_hours', 'break_time', 'phone_usage', 'sleep_hours']]
y = data['productivity']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predicted Productivity:", predictions)

# Graph: Study hours vs Productivity
plt.scatter(data['study_hours'], data['productivity'])
plt.xlabel("Study Hours")
plt.ylabel("Productivity")
plt.title("Study vs Productivity")
plt.show()