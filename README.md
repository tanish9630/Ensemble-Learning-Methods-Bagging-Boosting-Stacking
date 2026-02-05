# Ensemble Learning Methods: Bagging, Boosting, and Stacking

This repository contains an implementation of various **Ensemble Learning** techniques to predict loan approval status. The project demonstrates the use of Bagging, Boosting, and Stacking classifiers to improve model performance over individual baseline models.

## Dataset
The dataset used is the **Loan Prediction Dataset**.
- **Input Features**: 12 features including Gender, Marital Status, Education, Income, Loan Amount, Credit History, etc.
- **Target Variable**: `Loan_Status` (Y/N)

## Models Implemented

### 1. Baseline Models
- Logistic Regression
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

### 2. Ensemble Models
- **Bagging**: Random Forest Classifier
- **Boosting**:
  - AdaBoost
  - Gradient Boosting
  - XGBoost (Extreme Gradient Boosting)
- **Stacking**:
  - **Base Models**: Logistic Regression, Decision Tree, KNN
  - **Meta Learner**: Random Forest

## Installation

To run this notebook, you need the following dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib xgboost
```

## Usage
Open the Jupyter Notebook `Ensemble Learning Methods.ipynb` and run the cells sequentially to see the implementation and evaluation of each model.

## Results
The notebook concludes with a comparison table showing **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC AUC** for all implemented models.
