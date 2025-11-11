
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


data = {
    'study_time': [1, 2, 3, 4, 5, 2, 4, 3, 5, 1, 3, 4, 2, 5, 1],
    'attendance': [70, 80, 90, 95, 100, 85, 75, 90, 98, 65, 82, 88, 77, 99, 60],
    'prior_grade': [50, 55, 70, 80, 90, 60, 75, 65, 85, 45, 68, 74, 59, 92, 40],
    'family_support': ['low', 'medium', 'high', 'high', 'high', 'medium', 'low', 'medium', 'high', 'low',
                       'medium', 'high', 'low', 'high', 'low'],
    'extracurricular': ['yes', 'no', 'yes', 'yes', 'no', 'no', 'yes', 'no', 'yes', 'no',
                        'yes', 'no', 'no', 'yes', 'no'],
    'final_grade': [55, 60, 75, 85, 95, 65, 70, 68, 90, 50, 73, 80, 63, 94, 45]
}

df = pd.DataFrame(data)
print("===== SAMPLE DATASET =====")
print(df.head())


le = LabelEncoder()
df['family_support'] = le.fit_transform(df['family_support'])
df['extracurricular'] = le.fit_transform(df['extracurricular'])

X = df.drop('final_grade', axis=1)
y = df['final_grade']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


models = {
    "Linear Regression": LinearRegression(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, learning_rate=0.1),
    "SVM": SVR(kernel='rbf')
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    results[name] = {'R2': r2, 'MAE': mae, 'RMSE': rmse}


print("\n===== MODEL PERFORMANCE COMPARISON =====")
for name, metrics in results.items():
    print(f"\n{name}")
    print(f"R2 Score: {metrics['R2']:.3f}")
    print(f"MAE: {metrics['MAE']:.2f}")
    print(f"RMSE: {metrics['RMSE']:.2f}")


new_student = pd.DataFrame({
    'study_time': [4],
    'attendance': [92],
    'prior_grade': [78],
    'family_support': le.transform(['medium']),
    'extracurricular': le.transform(['yes'])
})

new_student_scaled = scaler.transform(new_student)


best_model = RandomForestRegressor(n_estimators=100, random_state=42)
best_model.fit(X_train_scaled, y_train)
predicted_grade = best_model.predict(new_student_scaled)

print("\n===== PREDICTION FOR NEW STUDENT =====")
print(f"Predicted Final Grade: {round(predicted_grade[0], 2)} / 100")


import joblib
joblib.dump(best_model, "student_grade_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nModel and Scaler saved successfully!")
