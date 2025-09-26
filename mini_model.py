
# Smart Irrigation Classification - Optimized
# ---------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# 1. Load dataset
# ---------------------------
data = pd.read_csv("smart_irrigation.csv")

# ---------------------------
# 2. Convert temperature ranges to numeric
# ---------------------------
def convert_temp_range(temp):
    try:
        if '-' in str(temp):
            parts = temp.split('-')
            return (float(parts[0]) + float(parts[1])) / 2
        else:
            return float(temp)
    except:
        return 0

data['TEMPERATURE'] = data['TEMPERATURE'].apply(convert_temp_range)

# ---------------------------
# 3. Convert water requirement to categories
# ---------------------------
def categorize_water(w):
    if w < 5:
        return "Low"
    elif w <= 10:
        return "Medium"
    else:
        return "High"

data['Water_Class'] = data['WATER REQUIREMENT'].apply(categorize_water)

# ---------------------------
# 4. Features and target
# ---------------------------
X = data.drop(['WATER REQUIREMENT', 'Water_Class'], axis=1)
y = data['Water_Class']

# One-hot encode categorical columns
categorical_cols = X.select_dtypes(include='object').columns.tolist()
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# Scale numeric features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 5. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

# ---------------------------
# 6. Random Forest with Randomized Search (Faster)
# ---------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'criterion': ['gini']
}

rf_random = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=param_grid,
    n_iter=10,        # number of random parameter combinations
    cv=3,             # fewer folds to speed up
    scoring='accuracy',
    random_state=42
)

rf_random.fit(X_train, y_train)
best_rf = rf_random.best_estimator_
y_pred_rf = best_rf.predict(X_test)

# ---------------------------
# 7. Evaluation Metrics
# ---------------------------
print("Random Forest Best Params:", rf_random.best_params_)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision (macro):", precision_score(y_test, y_pred_rf, average='macro'))
print("Recall (macro):", recall_score(y_test, y_pred_rf, average='macro'))
print("F1-score (macro):", f1_score(y_test, y_pred_rf, average='macro'))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# ---------------------------
# 8. Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_test, y_pred_rf, labels=['Low','High'])
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Low','High'],
            yticklabels=['Low','High'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Random Forest Confusion Matrix')
plt.show()

# ---------------------------
# 9. Feature Importance
# ---------------------------
importances = best_rf.feature_importances_
feature_names = X.columns
indices = importances.argsort()[::-1]

plt.figure(figsize=(12,6))
plt.title("Feature Importance - Random Forest")
plt.bar(range(len(importances)), importances[indices], align='center')
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
plt.tight_layout()
plt.show()

# ---------------------------   now exaplain my model worlikng flow in thory form   

