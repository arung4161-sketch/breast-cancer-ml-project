import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import GridSearchCV
import os
import json

ARTIFACTS_DIR = '/Users/arunghosh/.gemini/antigravity/scratch/ml_project/artifacts'

def build_and_evaluate_models():
    # 1. Load Preprocessed Data
    train_data = pd.read_csv(os.path.join(ARTIFACTS_DIR, 'train_preprocessed.csv'))
    test_data = pd.read_csv(os.path.join(ARTIFACTS_DIR, 'test_preprocessed.csv'))
    
    X_train = train_data.drop('target', axis=1)
    y_train = train_data['target']
    X_test = test_data.drop('target', axis=1)
    y_test = test_data['target']

    # 2. Baseline Models Training
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42)
    }

    results = []
    trained_models = {}

    print("Training Baseline Models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=0) # 0 is Malignant
        rec = recall_score(y_test, y_pred, pos_label=0)
        f1 = f1_score(y_test, y_pred, pos_label=0)
        
        results.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'Precision (Malignant)': round(prec, 4),
            'Recall (Malignant)': round(rec, 4),
            'F1-Score (Malignant)': round(f1, 4)
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(ARTIFACTS_DIR, 'baseline_results.csv'), index=False)
    print("\nBaseline Results:\n", results_df)

    # 3. Model Evaluation and Error Analysis (Focusing on Random Forest as best baseline)
    rf_model = trained_models['Random Forest']
    y_pred_rf = rf_model.predict(X_test)
    y_prob_rf = rf_model.predict_proba(X_test)[:, 0] # Probabilities for Malignant (class 0)
    
    # Needs to flip probabilities if using pos_label=0 for roc_curve
    # Actually simpler to evaluate class 1 for roc and flip it or use standard:
    y_test_binary_malignant = (y_test == 0).astype(int)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_rf, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Malignant (0)', 'Benign (1)'], 
                yticklabels=['Malignant (0)', 'Benign (1)'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix - Random Forest Baseline')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'confusion_matrix_baseline.png'))
    plt.close()

    # ROC-AUC
    fpr, tpr, _ = roc_curve(y_test_binary_malignant, y_prob_rf)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.3f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Malignant Class')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'roc_curve.png'))
    plt.close()

    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test_binary_malignant, y_prob_rf)
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - Malignant Class')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'pr_curve.png'))
    plt.close()

    # 4. Model Improvement: Hyperparameter Tuning for Random Forest
    print("\nStarting Hyperparameter Tuning...")
    rf_params = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5],
        'criterion': ['gini', 'entropy']
    }
    
    # We prioritize Recall for malignant cases to avoid False Negatives
    from sklearn.metrics import make_scorer
    scorer = make_scorer(recall_score, pos_label=0)

    grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42), 
                               param_grid=rf_params, 
                               cv=5, 
                               scoring=scorer,
                               n_jobs=-1)
    
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_
    print("Best Parameters:", grid_search.best_params_)

    # Re-evaluate Tuned Model
    y_pred_tuned = best_rf.predict(X_test)
    
    improvement_results = {
        'Model': 'Random Forest (Tuned)',
        'Accuracy': round(accuracy_score(y_test, y_pred_tuned), 4),
        'Precision (Malignant)': round(precision_score(y_test, y_pred_tuned, pos_label=0), 4),
        'Recall (Malignant)': round(recall_score(y_test, y_pred_tuned, pos_label=0), 4),
        'F1-Score (Malignant)': round(f1_score(y_test, y_pred_tuned, pos_label=0), 4)
    }
    
    # Tuned confusion matrix
    cm_tuned = confusion_matrix(y_test, y_pred_tuned, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Greens', 
                xticklabels=['Malignant (0)', 'Benign (1)'], 
                yticklabels=['Malignant (0)', 'Benign (1)'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix - Random Forest Tuned')
    plt.savefig(os.path.join(ARTIFACTS_DIR, 'confusion_matrix_tuned.png'))
    plt.close()

    print("\nTuned Results:\n", improvement_results)
    
    with open(os.path.join(ARTIFACTS_DIR, 'improvement_results.json'), 'w') as f:
        json.dump({'baseline': results_df[results_df['Model'] == 'Random Forest'].to_dict('records')[0], 
                   'tuned': improvement_results}, f)


if __name__ == "__main__":
    build_and_evaluate_models()
