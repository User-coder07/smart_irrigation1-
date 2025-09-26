# ---------------------------
# Smart Irrigation Classification - Single Model with 2x2 Confusion Matrix
# ---------------------------

import pandas as pd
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
data['TEMPERATURE'] = data['TEMPERATURE'].astype(str).str.replace(' ', '')
data['TEMPERATURE'] = data['TEMPERATURE'].str.split('-').apply(lambda x: sum([float(i) for i in x])/len(x) if len(x)>1 else float(x[0]))

# ---------------------------
# 3. Convert water requirement to categories
# ---------------------------
data['Water_Class'] = pd.cut(
    data['WATER REQUIREMENT'],
    bins=[-1, 5, 10, data['WATER REQUIREMENT'].max()+1],
    labels=['Low','Medium','High']
)

# ---------------------------
# 4. Features and target
# ---------------------------
X = data.drop(['WATER REQUIREMENT', 'Water_Class'], axis=1)
y = data['Water_Class']

X = pd.get_dummies(X, drop_first=True)
X_scaled = StandardScaler().fit_transform(X)

# ---------------------------
# 5. Train-test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, shuffle=True)

# ---------------------------
# 6. Random Forest with Randomized Search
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
    n_iter=10,
    cv=3,
    scoring='accuracy',
    random_state=42
)

rf_random.fit(X_train, y_train)
best_rf = rf_random.best_estimator_
y_pred = best_rf.predict(X_test)

# ---------------------------
# 7. Evaluation Metrics
# ---------------------------
print("Random Forest Best Params:", rf_random.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision (macro):", precision_score(y_test, y_pred, average='macro'))
print("Recall (macro):", recall_score(y_test, y_pred, average='macro'))
print("F1-score (macro):", f1_score(y_test, y_pred, average='macro'))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------
# 8.  Confusion Matrix (Low vs High)
# ---------------------------
mask = y_test.isin(['Low','High'])
y_test_2class = y_test[mask]
y_pred_2class = y_pred[mask]

cm = confusion_matrix(y_test_2class, y_pred_2class, labels=['Low','High'])

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Low','High'],
            yticklabels=['Low','High'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix (Low vs High)')
plt.show()

print("Confusion Matrix:\n", cm)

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
