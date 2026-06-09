import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

# DATA PREPARATION
data = pd.read_csv('Credit_Card.csv', sep=';', low_memory=False)

# Drop unnecessary columns
columns_to_drop = ['risk_leak', 'LIMIT_BAL_LOG']
data = data.drop(columns=[col for col in columns_to_drop if col in data.columns])

# Encode categorical variable
data['CITY'] = LabelEncoder().fit_transform(data['CITY'].astype(str))

if 'ID' in data.columns:
    data = data.drop('ID', axis=1)

X = data.drop('default.payment.next.month', axis=1)
y = data['default.payment.next.month']

# Handle missing values by replacing with median
X = X.fillna(X.median())
print(f"Missing values after imputation: {X.isnull().sum().sum()}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_final = np.nan_to_num(X_scaled) 
print(f"Remaining NaNs (safety check): {np.isnan(X_final).sum()}")

#Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y, test_size=0.2, random_state=42
)

#MODEL TRAINING
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(),
    'SVM': SVC(probability=True),
    'KNN': KNeighborsClassifier()
}

print("Training models...")
for name, model in models.items():
    model.fit(X_train, y_train)

print("All models trained successfully.\n")

#EVALUATION
for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"--- {name} ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}\n")

# 1. Confusion Matrices
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues', cbar=False)
    ax.set_title(name)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')

plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# 2. ROC Curves
plt.figure(figsize=(8, 6))
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc_val:.3f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# HYPERPARAMETER TUNING 
print("Running Grid Search for Random Forest...")
param_grid = {
    'n_estimators': [100, 200], 
    'max_depth': [10, 20, None]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42), 
    param_grid, 
    cv=3, 
    scoring='f1', 
    n_jobs=-1
)
grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print(f"Best parameters found: {grid_search.best_params_}")

y_pred_tuned = best_rf.predict(X_test)
print(f"F1 Score (After Tuning): {f1_score(y_test, y_pred_tuned):.4f}")



#SHAP values (using a subset of 200 samples for performance)
print("Calculating SHAP values...")
explainer = shap.TreeExplainer(best_rf)
shap_values = explainer.shap_values(X_test[:200])

feature_names = data.drop('default.payment.next.month', axis=1).columns.tolist()
sv = shap_values[1] if isinstance(shap_values, list) else shap_values

shap.summary_plot(sv, X_test[:200], feature_names=feature_names, show=False)
plt.savefig('shap_summary.png', dpi=150, bbox_inches='tight')
plt.show()

#Standard Feature Importance
importances = pd.Series(best_rf.feature_importances_, index=feature_names).sort_values()

plt.figure(figsize=(10, 8))
importances.tail(15).plot(kind='barh', color='steelblue')
plt.title('Top 15 Feature Importances (Random Forest)')
plt.xlabel('Importance Score')
plt.savefig('feature_importance_rf.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTop 10 Important Features:")
print(importances.sort_values(ascending=False).head(10))
