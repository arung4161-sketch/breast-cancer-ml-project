# Exploratory Data Analysis & Preprocessing Report

## Dataset Overview
The **Breast Cancer Wisconsin (Diagnostic)** dataset was successfully loaded. 
- **Samples:** 569
- **Features:** 30 numeric predictive attributes.
- **Missing Values:** 0 

## Class Balance
![Class Balance](artifacts/class_balance.png)
The target variable indicates the diagnosis (0 = Malignant, 1 = Benign). The dataset exhibits a slight imbalance, with roughly 63% benign cases and 37% malignant cases. This imbalance was accounted for during the train/test split.

## Feature Distributions
![Feature Distributions](artifacts/feature_distributions.png)
The distributions of features such as mean radius, texture, perimeter, area, and smoothness were analyzed. Malignant tumors generally show higher mean values and wider variance for features like radius, perimeter, and area compared to benign tumors, making these features strong predictors.

## Feature Correlations
![Correlation Heatmap](artifacts/correlation_heatmap.png)
The correlation matrix highlights that several features are highly correlated with each other (`|r| > 0.9`), such as radius, perimeter, and area. Our script identified 21 such highly correlated pairs. This multicollinearity is expected since perimeter and area are derived from radius. Tree-based models can handle this natively, but linear models like Logistic Regression might benefit from regularization or feature selection/dimensionality reduction (like PCA) in future improvements.

## Preprocessing Pipeline
1.  **Missing Values:** No missing values were found, so no imputation was necessary.
2.  **Dataset Split:** The data was split into a training set (80%) and a testing set (20%). Given the slight class imbalance, a **stratified split** was used to ensure the train and test sets have the same proportion of malignant/benign samples.
3.  **Feature Scaling:** All 30 numerical features were scaled using `StandardScaler` (Z-score normalization). This transforms the data so that each feature has a mean of 0 and a standard deviation of 1. This step is critical for models sensitive to the scale of features, such as Logistic Regression, ensuring large-magnitude features (like area) do not dominate small-magnitude features (like smoothness).

The preprocessed and scaled training and testing datasets have been saved as CSV files (`train_preprocessed.csv`, `test_preprocessed.csv`) in the artifacts directory for reliable model ingestion.
