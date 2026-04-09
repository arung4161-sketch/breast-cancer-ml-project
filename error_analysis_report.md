# Model Evaluation and Error Analysis

This analysis focuses on the **Random Forest** model, exploring its errors and attempting to improve its performance through hyperparameter tuning.

## Evaluation Techniques

### Confusion Matrix (Baseline Random Forest)
![Confusion Matrix - Baseline](artifacts/confusion_matrix_baseline.png)
The baseline model correctly identified 39 of 42 malignant cases (True Positives) and 70 of 72 benign cases (True Negatives). 

### Error Analysis
- **False Negatives (3 cases):** The model predicted 'Benign' when the tumor was actually 'Malignant'. In a healthcare context, this is the most dangerous error, as a patient with breast cancer might be sent home without treatment. 
- **False Positives (2 cases):** The model predicted 'Malignant' when the tumor was actually 'Benign'. While stressful for the patient and leading to unnecessary biopsies, it is generally considered less harmful than a false negative.

*(Note: In `sklearn`, class `0` is Malignant. The top-left quadrant represents True Positives for Malignant).*

### ROC-AUC Curve
![ROC Curve](artifacts/roc_curve.png)
The Receiver Operating Characteristic (ROC) curve plots the True Positive Rate against the False Positive Rate at various threshold settings. The Area Under the Curve (AUC) is very close to 1.0, indicating excellent discriminative ability between the two classes.

### Precision-Recall Curve
![PR Curve](artifacts/pr_curve.png)
The PR curve highlights the tradeoff between precision and recall. For this medical use case, we strongly desire to operate at a point on this curve where Recall is near 1.0, even if it costs some Precision.

## Model Improvement

To improve the Random Forest, specifically targeting a reduction in False Negatives (increasing Recall), we applied **Hyperparameter Tuning** using `GridSearchCV`. We optimized for `recall_score`.

**Tuned Parameters:**
- `criterion`: 'entropy' (changed from default 'gini')
- `max_depth`: None
- `min_samples_split`: 2
- `n_estimators`: 50 (reduced from default 100)

### Before vs. After Comparison

![Confusion Matrix - Tuned](artifacts/confusion_matrix_tuned.png)

| Metric | Baseline Random Forest | Tuned Random Forest |
| :--- | :---: | :---: |
| **Accuracy** | 0.9561 | 0.9561 |
| **Precision (Malignant)** | 0.9512 | 0.9512 |
| **Recall (Malignant)** | 0.9286 | 0.9286 |
| **F1-Score (Malignant)** | 0.9398 | 0.9398 |

**Outcome:** Interestingly, the hyperparameter tuning via GridSearch prioritizing recall arrived at parameters that yielded the *exact same performance metrics* on the test set. 

**Interpretation:** The baseline Random Forest was already performing near its theoretical limit for this specific train/test split. The 3 False Negative cases are likely highly anomalous data points (e.g., malignant cells that visibly strongly resemble benign cells) that tree-based boundaries simply cannot isolate without severely overfitting the training data. Future improvements would likely require a different model class entirely (like the Logistic Regression model, which performed better), or fundamentally altering the dataset (e.g., SMOTE to synthesize more malignant examples).
