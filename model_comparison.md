# Baseline Model Comparison

Three standard classification models were trained and evaluated on the preprocessed dataset. Because detecting malignant cases (Class 0) is the primary goal, we focus heavily on Recall and F1-Score for the malignant class.

## Evaluation Metrics

| Model | Accuracy | Precision (Malignant) | Recall (Malignant) | F1-Score (Malignant) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9825 | 0.9762 | 0.9762 | 0.9762 |
| Random Forest | 0.9561 | 0.9512 | 0.9286 | 0.9398 |
| Decision Tree | 0.9123 | 0.8478 | 0.9286 | 0.8864 |

## Model Selection

**Logistic Regression** performed the best across all metrics, achieving an exceptional F1-score of ~97.6% on the test set. It strongly outperformed the tree-based models on this specific dataset, likely because the relationships between the cytological features and malignancy are largely linear. 

However, for the purpose of demonstrating model improvement and non-linear feature interaction analysis, we will focus our **Error Analysis and Improvement** phase on the **Random Forest** model. It provides a strong baseline (Accuracy 95.6%) but has room for improvement in reducing False Negatives (improving Recall from 92.8%).
