import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# Set up artifacts directory
ARTIFACTS_DIR = '/Users/arunghosh/.gemini/antigravity/scratch/ml_project/artifacts'
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def perform_eda_and_preprocessing():
    # 1. Load the dataset
    print("Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # Identify basic info
    print(df.info())
    print("\nDescriptive Statistics:\n", df.describe())
    
    # 2. EDA: Class Balance
    plt.figure(figsize=(6, 4))
    sns.countplot(x='target', data=df)
    plt.title('Class Balance (0 = Malignant, 1 = Benign)')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'class_balance.png'))
    plt.close()
    print("Saved class balance plot.")

    # 3. EDA: Feature Distributions
    # Selecting a subset of features for clean visualization (mean radius, mean texture, etc.)
    features_to_plot = ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(features_to_plot, 1):
        plt.subplot(2, 3, i)
        sns.histplot(data=df, x=col, hue='target', kde=True, bins=30)
        plt.title(f'Distribution of {col}')
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'feature_distributions.png'))
    plt.close()
    print("Saved feature distributions plot.")

    # 4. EDA: Feature Correlations
    plt.figure(figsize=(20, 16))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'correlation_heatmap.png'))
    plt.close()
    print("Saved correlation heatmap.")
    
    # Identifying highly correlated features (absolute correlation > 0.9)
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.9:
                high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    print(f"\nFound {len(high_corr_pairs)} highly correlated feature pairs (|r| > 0.9).")
    
    # 5. Preprocessing
    print("\nStarting Preprocessing...")
    
    # Handling missing values (Scikit-learn dataset is clean, but normally we'd check)
    print("Missing values in dataset:", df.isnull().sum().sum())
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Train-test split (stratified due to slight imbalance)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # Scaling numerical data
    # StandardScaler uses z-score normalization (mean=0, variance=1)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Combine back for saving (optional, but good practice for later notebook use)
    train_data = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_data['target'] = y_train.values
    test_data = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_data['target'] = y_test.values
    
    train_data.to_csv(os.path.join(ARTIFACTS_DIR, 'train_preprocessed.csv'), index=False)
    test_data.to_csv(os.path.join(ARTIFACTS_DIR, 'test_preprocessed.csv'), index=False)
    print("Preprocessing complete. Scaled train/test data saved to artifacts directory.")

if __name__ == "__main__":
    perform_eda_and_preprocessing()
