#!/usr/bin/env python
# coding: utf-8

# In[2]:


# 1. IMPORTS & SETUP
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, recall_score, roc_curve, auc
import joblib

# Load Data
df = pd.read_csv('data/heart_disease_uci.csv')

# PHASE 1: DATA CLEANING & PREPROCESSING 

# 1.1 Rename columns to standard English medical terminology
df = df.drop(columns=['id', 'dataset'])
df.columns = [
    'age', 'sex', 'chest_pain_type', 'resting_bp', 'cholesterol', 
    'fasting_bs', 'resting_ecg', 'max_heart_rate', 'exercise_angina', 
    'st_depression', 'st_slope', 'num_major_vessels', 'thalassemia', 'target'
]

# 1.2 Handling Missing Values 
# Dropping columns with >50% missing data based on initial analysis
df = df.drop(columns=['num_major_vessels', 'thalassemia'])

# Imputing remaining missing values
numeric_cols = ['resting_bp', 'cholesterol', 'max_heart_rate', 'st_depression']
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = ['fasting_bs', 'exercise_angina', 'st_slope']
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Drop residual rows with nulls (for minimal data loss)
df.dropna(inplace=True)

# 1.3 Target Engineering (Binary Classification)
# Converting multi-class severity (1-4) to a single "Sick" class (1)
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

# PHASE 2: EXPLORATORY DATA ANALYSIS (EDA) 

# Correlation Matrix to identify linear relationships
df_analysis = df.copy()
le = LabelEncoder()
for col in df_analysis.select_dtypes(include=['object']).columns:
    df_analysis[col] = le.fit_transform(df_analysis[col])

plt.figure(figsize=(12, 10))
sns.heatmap(df_analysis.corr(), annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
plt.title('Heat Map: Clinical Correlations')
plt.show()

# PHASE 3: MODELING 

# 3.1 Data Preparation (One-Hot Encoding)
df_ready = pd.get_dummies(df, drop_first=True)
X = df_ready.drop('target', axis=1)
y = df_ready['target']

# 3.2 Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3.3 Baseline Model: Logistic Regression (Scaled)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(solver='liblinear', random_state=42)
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)

print(f"Baseline Accuracy: {accuracy_score(y_test, y_pred_log):.2f}")

# 3.4 Advanced Model: Random Forest (The Chosen Model)
# Using Random Forest to capture non-linear patterns (e.g. Cholesterol thresholds)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# PHASE 4: EVALUATION 

print(f"\nRandom Forest Results")
print(f"Global Precision (Accuracy): {accuracy_score(y_test, y_pred_rf):.2f}")
print(f"Sensitivity (Recall): {recall_score(y_test, y_pred_rf):.2f}\n")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# 4.1 Feature Importance Visualization
importances = rf_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Variable': X.columns,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Variable', data=feature_importance_df, palette='viridis')
plt.title('Feature Importance (Random Forest)')
plt.show()

# 4.2 ROC Curve & AUC
y_probs = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Chance (0.5)')
plt.title('Diagnostic Capability (ROC)')
plt.legend(loc="lower right")
plt.show()

print(f"The Final AUC is: {roc_auc:.4f}")

# PHASE 5: DEPLOYMENT

# Saving the model and column structure for production
cardiovascular_insight = 'cardiovascular_insight_v1.joblib'
column_names = 'column_names.joblib'

joblib.dump(rf_model, cardiovascular_insight)
joblib.dump(X_train.columns, column_names)

print(f"\nSUCCESS: Model saved as '{cardiovascular_insight}'")
print("Ready for deployment.")

