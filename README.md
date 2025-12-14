## Cardiac Risk Prediction: From Raw Data to Diagnostic AI

# Project Overview
This project develops a machine learning model to predict the presence of heart disease in patients based on 14 clinical attributes. Using a dataset of 918 patients, the goal was to build a robust diagnostic tool capable of distinguishing between healthy and high-risk individuals with high sensitivity.

# Key Insights
1. **Data Integrity:** The raw dataset contained massive gaps (over 50% missing values in vessels and thalassemia columns). A strategic amputation and imputation strategy was applied to save 99% of the patient rows.
2. **The "Cholesterol Paradox":** Initial linear correlation analysis suggested cholesterol was irrelevant. However, the Non-Linear Random Forest model revealed it as the **2nd most critical predictor**, proving that biological risk factors often work in thresholds rather than linear progressions.
3. **Performance:** The final model achieved an **AUC of 0.87**, significantly outperforming the logistic regression baseline.

# Tech Stack
1. **Python:** Pandas, NumPy
2. **Visualization:** Seaborn, Matplotlib
3. **Machine Learning:** Scikit-Learn (Logistic Regression, Random Forest)
4. **Deployment:** Joblib

# Methodology

# 1. Data Cleaning (The Surgery)
1. **Amputation:** Dropped `num_major_vessels` and `thalassemia` due to >50% missing data.
2. **Imputation:** Applied Median imputation for numerical vitals and Mode for categorical variables.
3. **Target Engineering:** Converted the multi-class target (0-4 scale) into a binary classification (Healthy vs. Sick) to balance the classes (45% vs 55%).

# 2. Exploratory Data Analysis (EDA)
* Analyzed linear correlations using Heatmaps.
* Identified `exercise_angina` and `st_depression` as strong initial indicators.

# 3. Modeling Evolution
1. **Baseline (Logistic Regression):** Achieved 78% accuracy but struggled with convergence due to unscaled data.
2. **Optimization:** Applied `StandardScaler` to fix convergence, but false negatives remained high (22 missed cases).
3. **Final Model (Random Forest):** Implemented an ensemble method to capture non-linear patterns.
    * **Accuracy:** 81%
    * **Recall (Sensitivity):** 82%
    * **AUC:** 0.87

# 4. Deployment
The final model and the column structure were serialized using `joblib` for future inference without retraining.

# Results Visualized
1. **ROC Curve:** AUC 0.87 (High Diagnostic Capability)
2. **Feature Importance:** 1. Max Heart Rate, 2. Cholesterol, 3. ST Depression.

# Author
*Enzo Leonardo Edison Sierra Vera - Biomedical Scientist & Data Analyst*