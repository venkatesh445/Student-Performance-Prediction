
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load dataset
data = pd.read_csv('students.csv')

# Features and target
X = data[['study_hours', 'attendance', 'previous_marks', 'assignments', 'participation']]
y = data['result']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print('Model Accuracy:', accuracy)

# Save model
pickle.dump(model, open('student_model.pkl', 'wb'))

print('Model Saved Successfully')
