# -*- coding: utf-8 -*-
# Auto-generated from Lab7.ipynb
# ------------------------------------------------------------


# %% [markdown] Cell 1
# ## Lab 7: Ensemble Learning Methods – Bagging, Boosting, Stacking

# %% [markdown] Cell 2
# ### A. Data Understanding and Preprocessing

# %% [markdown] Cell 3
# #### 1. Load the dataset and display shape, data types, and summary statistics.

# %% Code Cell 4


# %% [markdown] Cell 5
# #### 2.	Handle missing values (mean/mode as applicable).

# %% Code Cell 6


# %% [markdown] Cell 7
# #### 3.	Convert categorical features using Label Encoding or One-Hot Encoding.

# %% Code Cell 8


# %% [markdown] Cell 9
# #### 4.	Convert target variable Loan_Status to binary: Y = 1, N = 0

# %% Code Cell 10


# %% [markdown] Cell 11
# #### 5.	Split the dataset into train and test (80:20)

# %% Code Cell 12


# %% [markdown] Cell 13
# ### B. Baseline Classification Models

# %% [markdown] Cell 14
# #### 1.	Train and evaluate the following models:
# ##### o	Logistic Regression
# ##### o	Decision Tree Classifier
# ##### o	K-Nearest Neighborss

# %% Code Cell 15


# %% [markdown] Cell 16
# #### 2.	Evaluate on the test set using:
# ##### o	Confusion Matrix
# ##### o	Accuracy, Precision, Recall, F1-Score, ROC AUC

# %% Code Cell 17


# %% [markdown] Cell 18
# #### 3.	Record these values in the comparison table.

# %% Code Cell 19


# %% [markdown] Cell 20
# ### C. Ensemble Models

# %% [markdown] Cell 21
# #### 1.	Apply the following ensemble algorithms:
# ##### o	Random Forest (Bagging)
# ##### o	AdaBoost
# ##### o	Gradient Boosting
# ##### o	XGBoost

# %% Code Cell 22


# %% [markdown] Cell 23
# #### 2.	For each model:
# ##### o	Train and test
# ##### o	Print confusion matrix, accuracy, precision, recall, F1-score, ROC AUC
# ##### o	Plot ROC curve

# %% Code Cell 24


# %% [markdown] Cell 25
# ### D. Stacking

# %% [markdown] Cell 26
# #### 1.	Use Logistic Regression, Decision Tree, and KNN as base models.

# %% Code Cell 27


# %% [markdown] Cell 28
# #### 2.	Use Random Forest as the meta-learner.

# %% Code Cell 29


# %% [markdown] Cell 30
# #### 3.	Implement stacking using sklearn.ensemble.StackingClassifier

# %% Code Cell 31


# %% [markdown] Cell 32
# #### 4.	Evaluate on test set and compare with previous results.

# %% Code Cell 33


# %% [markdown] Cell 34
# ### E. Model Comparison Table

# %% [markdown] Cell 35
#
# # Exercise 2: Baseline Classification Models
#
# This section includes:
# 1. Training and evaluating baseline models:
#    - Logistic Regression  
#    - Decision Tree Classifier  
#    - K-Nearest Neighbors  
# 2. Evaluation metrics on the test set:
#    - Confusion Matrix  
#    - Accuracy, Precision, Recall, F1-Score, ROC AUC  
# 3. Storing results in a comparison table.

# %% Code Cell 36

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score
)
import pandas as pd

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier()
}

results = []

for model_name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob) if y_prob is not None else "N/A"
    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC AUC": roc
    })

    print(f"\nModel: {model_name}")
    print("Confusion Matrix:\n", cm)
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC AUC: {roc}")

# Comparison Table
results_df = pd.DataFrame(results)
display(results_df)

