# Ad Click Prediction using Logistic Regression

# Project Overview

This project is an end-to-end Machine Learning classification system built using Logistic Regression to predict whether a user will click on an advertisement.

The project includes:

* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature engineering
* Logistic Regression training
* Model evaluation
* Error analysis
* Model serialization
* FastAPI deployment
* Public API testing using ngrok

This project was built completely in Google Colab and deployed using FastAPI.

---

# Problem Statement

Given user behavioral data such as:

* Daily Time Spent on Site
* Age
* Area Income
* Daily Internet Usage
* Gender

predict whether the user:

* Clicks on the advertisement (1)
* Does not click on the advertisement (0)

This is a:

# Binary Classification Problem

---

# Dataset Features

| Feature                  | Description                 |
| ------------------------ | --------------------------- |
| Daily Time Spent on Site | Time user spends on website |
| Age                      | User age                    |
| Area Income              | Income of user's area       |
| Daily Internet Usage     | Daily internet usage        |
| Male                     | Gender indicator            |
| Clicked on Ad            | Target variable             |

---

# Machine Learning Workflow

```text
Data Collection
      ↓
Data Cleaning
      ↓
Exploratory Data Analysis
      ↓
Feature Selection
      ↓
Train-Test Split
      ↓
Feature Scaling
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Deployment
```

---

# What is Logistic Regression?

Logistic Regression is a supervised machine learning algorithm used for:

# Classification Problems

It predicts probabilities instead of continuous values.

---

# Why is it Called Regression?

Even though it performs classification, it uses a regression-style equation internally.

The output is then converted into probability using the sigmoid function.

---

# Logistic Regression Formula

The linear equation:

```math
z = w_1x_1 + w_2x_2 + ... + b
```

Where:

* x = input features
* w = weights/coefficients
* b = bias/intercept

---

# Sigmoid Function

The sigmoid function converts output into probability.

```math
\sigma(z) = \frac{1}{1 + e^{-z}}
```

---

# Sigmoid Function Range

```text
0 to 1
```

This makes Logistic Regression suitable for binary classification.

---

# Classification Decision Boundary

Typical threshold:

```text
Probability >= 0.5 → Class 1
Probability < 0.5 → Class 0
```

---

# Why Feature Scaling is Important

Logistic Regression is distance and gradient based.

Large feature values can dominate training.

Feature scaling:

* improves convergence
* stabilizes optimization
* improves model performance

---

# StandardScaler Formula

```math
z = \frac{x - \mu}{\sigma}
```

Where:

* x = original value
* μ = mean
* σ = standard deviation

---

# Train-Test Split

Dataset was split into:

* 80% training data
* 20% testing data

Purpose:

* train model on training data
* evaluate generalization on unseen data

---

# Loss Function in Logistic Regression

Logistic Regression uses:

# Log Loss / Binary Cross Entropy

---

# Binary Cross Entropy Formula

```math
Loss = -\frac{1}{N} \sum [y \log(p) + (1-y) \log(1-p)]
```

Where:

* y = actual label
* p = predicted probability

---

# Why We Use Log Loss

Log Loss:

* penalizes wrong confident predictions heavily
* measures probability quality
* helps optimize classification performance

---

# Optimization Algorithm

Logistic Regression learns using:

# Gradient Descent

---

# Gradient Descent Idea

Gradient Descent updates weights iteratively to minimize loss.

Update rule:

```math
w = w - \alpha \frac{\partial L}{\partial w}
```

Where:

* α = learning rate
* L = loss function

---

# Important Logistic Regression Assumptions

1. Linear relationship between features and log odds
2. Little multicollinearity
3. Independent observations
4. No extreme outliers

---

# Evaluation Metrics

# 1. Accuracy

Measures overall correctness.

Formula:

```math
Accuracy = \frac{TP + TN}{TP + TN + FP + FN}
```

---

# 2. Precision

Measures:

# out of predicted positives, how many were correct

Formula:

```math
Precision = \frac{TP}{TP + FP}
```

---

# 3. Recall

Measures:

# out of actual positives, how many were found

Formula:

```math
Recall = \frac{TP}{TP + FN}
```

---

# 4. F1 Score

Balances precision and recall.

Formula:

```math
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
```

---

# 5. ROC-AUC

Measures model’s ability to separate classes.

Higher AUC:

* better class separation
* stronger classification performance

Range:

```text
0 to 1
```

---

# Confusion Matrix

|                 | Predicted Positive | Predicted Negative |
| --------------- | ------------------ | ------------------ |
| Actual Positive | TP                 | FN                 |
| Actual Negative | FP                 | TN                 |

---

# Important Terms

| Term | Meaning        |
| ---- | -------------- |
| TP   | True Positive  |
| TN   | True Negative  |
| FP   | False Positive |
| FN   | False Negative |

---

# Overfitting

Overfitting occurs when model memorizes training data and performs poorly on unseen data.

Signs:

* very high training accuracy
* low test accuracy

---

# Underfitting

Underfitting occurs when model is too simple to learn patterns.

Signs:

* low train accuracy
* low test accuracy

---

# Regularization

Regularization reduces overfitting.

Types:

## L1 Regularization (Lasso)

Adds:

```math
\lambda \sum |w|
```

Can shrink some weights to zero.

---

## L2 Regularization (Ridge)

Adds:

```math
\lambda \sum w^2
```

Prevents large coefficients.

---

# Advantages of Logistic Regression

* Simple and fast
* Interpretable
* Works well on linearly separable data
* Produces probabilities
* Easy to deploy

---

# Limitations of Logistic Regression

* Assumes linear relationship
* Struggles with complex nonlinear data
* Sensitive to outliers
* Requires feature scaling

---

# Project Architecture

```text
Client Request
      ↓
FastAPI Backend
      ↓
Preprocessing
      ↓
Logistic Regression Model
      ↓
Prediction Response
```

---

# Deployment Workflow

The trained model was:

1. Serialized using pickle
2. Loaded into FastAPI backend
3. Exposed using REST API
4. Publicly accessible through ngrok

---

# API Endpoint

```text
POST /predict
```

Input:

```json
{
  "Daily_Time_Spent_on_Site": 90,
  "Age": 28,
  "Area_Income": 70000,
  "Daily_Internet_Usage": 280,
  "Male": 1
}
```

Example Output:

```json
{
  "prediction": "Will Click",
  "click_probability": 0.98
}
```

---

# Technologies Used

| Technology   | Purpose                  |
| ------------ | ------------------------ |
| Python       | Programming language     |
| Pandas       | Data processing          |
| NumPy        | Numerical computation    |
| Scikit-learn | Machine learning         |
| Matplotlib   | Visualization            |
| Seaborn      | Visualization            |
| FastAPI      | Backend API              |
| Uvicorn      | ASGI server              |
| ngrok        | Public deployment tunnel |
| Google Colab | Development environment  |

---

# Key Learning Outcomes

This project helped understand:

* Supervised Learning
* Binary Classification
* Logistic Regression Theory
* Gradient Descent
* Loss Functions
* Evaluation Metrics
* Feature Scaling
* Model Serialization
* API Development
* ML Deployment
* Real-time Inference

---

# Interview Questions Preparation

## What is Logistic Regression?

A supervised machine learning algorithm used for classification problems that predicts probabilities using the sigmoid function.

---

## Why use sigmoid function?

To convert linear outputs into probabilities between 0 and 1.

---

## Difference between Linear and Logistic Regression?

| Linear Regression          | Logistic Regression            |
| -------------------------- | ------------------------------ |
| Predicts continuous values | Predicts probabilities/classes |
| Uses linear function       | Uses sigmoid function          |
| Regression task            | Classification task            |

---

## Why scaling is important?

Scaling ensures all features contribute equally and improves optimization convergence.

---

## What is Log Loss?

A classification loss function that penalizes incorrect confident predictions.

---

## What is ROC-AUC?

A metric measuring class separation ability of the model.

---

## What causes overfitting?

When model memorizes training data instead of learning generalized patterns.

---

## Why use FastAPI?

FastAPI provides:

* fast API performance
* automatic Swagger documentation
* async support
* simple deployment

---

# Future Improvements

Possible future upgrades:

* Decision Trees
* Random Forest
* XGBoost
* Hyperparameter tuning
* Docker deployment
* Cloud deployment
* ML pipelines
* MLOps integration

---

# Final Outcome

Successfully built and deployed an end-to-end machine learning classification system using Logistic Regression and FastAPI with real-time prediction capability.
