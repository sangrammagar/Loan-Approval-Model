# Loan Approval Prediction using Artificial Neural Network (TensorFlow)

## Project Overview

This project builds a **Machine Learning model to predict loan approval status** based on an applicant’s financial and personal attributes. The model uses an **Artificial Neural Network (ANN) implemented with TensorFlow/Keras** to classify whether a loan application will be **approved (1) or rejected (0)**.

The dataset contains **45,000 records** with both **numerical and categorical features** related to financial risk.

---

# Dataset Information

**Source:** Synthetic dataset inspired by credit risk datasets on Kaggle.

**Total Records:** 45,000
**Total Features:** 13 input features + 1 target variable

### Features

| Feature                        | Description                    |
| ------------------------------ | ------------------------------ |
| person_age                     | Age of applicant               |
| person_gender                  | Gender                         |
| person_education               | Highest education level        |
| person_income                  | Annual income                  |
| person_emp_exp                 | Years of employment experience |
| person_home_ownership          | Home ownership type            |
| loan_amnt                      | Loan amount requested          |
| loan_intent                    | Purpose of loan                |
| loan_int_rate                  | Loan interest rate             |
| loan_percent_income            | Loan to income ratio           |
| cb_person_cred_hist_length     | Credit history length          |
| credit_score                   | Credit score                   |
| previous_loan_defaults_on_file | Previous loan defaults         |

### Target Variable

| Column      | Description                                       |
| ----------- | ------------------------------------------------- |
| loan_status | Loan approval status (1 = Approved, 0 = Rejected) |

---

# Project Workflow

1. Data Loading
2. Data Preprocessing
3. Encoding Categorical Variables
4. Feature Scaling
5. Train-Test Split
6. Model Building using ANN
7. Model Training
8. Model Evaluation
9. ROC Curve Analysis

---

# Model Architecture

Artificial Neural Network:

```
Input Layer (13 Features)

Dense Layer (64 neurons) + ReLU

Dense Layer (32 neurons) + ReLU

Dense Layer (16 neurons) + ReLU

Output Layer (1 neuron) + Sigmoid
```

---

# Technologies Used

* Python
* TensorFlow / Keras
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

---

# Model Performance

| Metric        | Value  |
| ------------- | ------ |
| Accuracy      | ~90.7% |
| ROC-AUC Score | 0.963  |

The ROC curve shows strong classification ability with the curve close to the **top-left corner**, indicating high **true positive rate** and low **false positive rate**.

---

# Example ROC Curve

The ROC curve evaluates the model's ability to distinguish between approved and rejected loans.

AUC Score:

```
AUC = 0.963
```

This indicates **excellent model performance**.
