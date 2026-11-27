
# Health Insurance Purchase Prediction (ML Classifiers Comparison)

A Google Colab machine learning project that predicts whether customers will purchase health insurance based on their **Age** and **Estimated Salary**. It compares five classical `scikit-learn` classification algorithms using accuracy, confusion matrices, and 2D decision boundary visualisations.

## Business Case Study
Given customer demographic data (`Social_Network_Ads.csv`), the goal is to:
1. Build and evaluate classification models to predict insurance purchases (`0` = Not Purchased, `1` = Purchased).
2. Visualise the training and test set decision boundaries graphically.
3. Predict outcomes for four specific customer profiles using the **Random Forest Classifier**.

## Model Comparison Results
All models were evaluated on a 75/25 train-test split (`random_state=0`) with `StandardScaler` feature scaling:

| Classification Model | Accuracy | Key Inference |
| :--- | :---: | :--- |
| **Logistic Regression** | 89% | Simple linear boundary; good baseline for small datasets |
| **K-Nearest Neighbours (K-NN)** | 93% | Lazy learner; highest accuracy with a smooth non-linear boundary |
| **Support Vector Machine (SVM)** | 90% | Accurate linear margin, but computationally intensive |
| **Decision Tree Classifier** | 91% | Eager learner; captures non-linear splits |
| **Random Forest Classifier** | 91% | Ensemble majority voting (`n_estimators=10`, `criterion='entropy'`); reduces overfitting |

### Random Forest Confusion Matrix (Test Set)
- **True Negatives (TN):** 63
- **False Positives (FP):** 5
- **False Negatives (FN):** 4
- **True Positives (TP):** 28
- **Overall Accuracy:** 91%

## Case Study Predictions (Random Forest)

| Age | Estimated Salary | Prediction |
| :---: | :---: | :--- |
| 30 | 87,000 | Will NOT Purchase (`0`) |
| 40 | 0 (No salary) | Will NOT Purchase (`0`) |
| 40 | 1,00,000 | Will Purchase (`1`) |
| 50 | 0 (No salary) | Will Purchase (`1`) |

## Tech Stack
- **Python** (Google Colab)
- **Data & Math:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `LogisticRegression`, `KNeighborsClassifier`, `SVC`, `DecisionTreeClassifier`, `RandomForestClassifier`)
- **Visualisation:** `matplotlib`

## How to Run
1. Open `health_insurance_classification.ipynb` in Google Colab.
2. Run all cells in order—the notebook automatically loads `Social_Network_Ads.csv` from GitHub.
3. In the final plotting cell, change `model_name` to `'Logistic Regression'`, `'K-NN'`, `'SVM'`, `'Decision Tree'`, or `'Random Forest'` to inspect each model's training and test decision boundaries.
