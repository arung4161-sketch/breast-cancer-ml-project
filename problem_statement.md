# Problem Statement: Breast Cancer Diagnosis

## Domain
**Healthcare / Medicine**

## Problem Definition
Breast cancer is one of the most common cancers diagnosed in women worldwide. Early detection and accurate diagnosis are critical for effective treatment and increasing survival rates. The diagnostic process often involves the analysis of a Fine Needle Aspirate (FNA) of a breast mass. The challenge is to accurately classify these tumors as either "benign" (non-cancerous) or "malignant" (cancerous) based on the characteristics of the cell nuclei present in the image of the FNA. We aim to build a machine learning model that can automate this diagnostic classification based on cytological features extracted from a digitized image of a fine needle aspirate (FNA) of a breast mass.

**Problem Type:** Binary Classification

## Dataset Selection
**Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset 
**Source:** UCI Machine Learning Repository (accessed via `sklearn.datasets`)

**Justification:**
1. **Relevance to Problem:** This dataset perfectly aligns with the diagnostic challenge mentioned above, directly measuring characteristics of cell nuclei from FNA to predict malignancy.
2. **Data Quality and Size:** The dataset contains 569 instances (samples) with 30 numeric, predictive attributes (features) each. There are no missing attribute values, making it highly suitable for baseline machine learning tasks.
3. **Availability of Features:** The 30 features are computed from a digitized image and accurately describe characteristics of the cell nuclei, such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. Three values (mean, standard error, and "worst" or largest) are provided for each characteristic.

## Target Variable & Success Criteria

### Target Variable
- **Diagnosis:** A binary label indicating whether the tumor is Malignant (typically encoded as 0) or Benign (typically encoded as 1).

### Success Metrics
Because this is a medical diagnostic task, detecting malignant cases is extremely critical, meaning False Negatives (predicting benign when it is actually malignant) are highly undesirable. Thus, our success criteria include:
- **Recall (Sensitivity):** We want a high recall for the malignant class to ensure we misdiagnose as few actual cancer cases as possible.
- **Precision:** While recall is preferred, precision ensures that patients are not unduly subjected to severe stress and invasive follow-up treatments unless necessary. 
- **F1-Score:** The harmonic mean of Precision and Recall will serve as a robust metric to balance both types of errors.
- **Accuracy:** The overall correctness of the model.

**Our goal is to baseline three standard models and optimize one to achieve an F1-score of >95% for the malignant class.**
