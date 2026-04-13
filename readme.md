# Credit Card Fraud Detection

This project focuses on detecting fraudulent transactions using Machine Learning techniques on an imbalanced dataset.

---

## 📌 Problem

Fraud detection is a highly **imbalanced classification** problem where fraudulent transactions are extremely rare compared to normal ones.

---

## ⚙Project Pipeline

1. **Data Loading**
2. **Feature Selection (from config)**
3. **Scaling (Robust / Standard / MinMax)**
4. **Handling Imbalance (SMOTE / Over / Under Sampling)**
5. **Model Training**

   * Logistic Regression
   * Neural Network (MLP)
6. **Threshold Tuning (Precision-Recall based)**
7. **Evaluation**

   * F1 Score
   * Confusion Matrix
   * Precision & Recall

---

## Models Used

* Logistic Regression
* Neural Network (MLPClassifier)

---

## Handling Imbalance

We used:

* SMOTE (Synthetic Minority Oversampling)
* Oversampling
* Undersampling

---

## Evaluation Strategy

Instead of using default threshold (0.5), we:

* Calculated optimal threshold using Precision-Recall curve
* Maximized F1 Score

---

## 📊 Results

| Model               | F1 Score |
| ------------------- | -------- | 
| Logistic Regression | ~0.81    |  
| Neural Network      | ~0.82    | 
---

## Visualizations

* Confusion Matrix
* Precision-Recall Curve
* ROC Curve

---

## 📁 Project Structure

```
├── data/
├── config/
├── utils/
│   ├── data.py
│   ├── eval.py
│   ├── helper.py
├── train.py
└── models/
```

---

## How to Run

```bash
pip install -r requirements.txt
python train.py
```

---

## Key Learnings

* Handling imbalanced data is critical
* Accuracy is misleading → F1 is better
* Threshold tuning improves performance significantly
* Config-driven pipelines are scalable

---


