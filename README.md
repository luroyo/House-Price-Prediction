# House Price Prediction

## Overview

This project aims to predict housing prices using machine learning techniques. It covers the full workflow from exploratory data analysis (EDA) to model training and evaluation.

The goal is to build a solid baseline model and improve performance using more advanced algorithms.

---

## Dataset

* Source: Kaggle - House Prices Dataset
* Target variable: `SalePrice`

---

## Project Structure

* `notebooks/`

  * `eda.ipynb`: exploratory data analysis

* `src/`

  * `preprocesing.py`: data preprocessing and model training pipeline

* `data/`

  * raw data

---

## Approach

1. Data exploration (EDA)
2. Handling missing values
3. Encoding categorical variables (One-Hot Encoding)
4. Building a preprocessing pipeline
5. Training models:

   * Linear Regression (baseline)
   * Random Forest
   * XGBoost

---

## Results

| Model             | RMSE |
|
| Linear Regression | 31143.32966960003|
| Random Forest     | 29501.74362950467|
| XGBoost           | 27737.78998994194|

XGBoost achieved the best performance, showing the ability to capture non-linear relationships in the data.

---

## Key Learnings

* Proper preprocessing significantly impacts model performance
* Tree-based models outperform linear models in this dataset
* Pipelines help avoid data leakage and improve code structure

---

## Future Improvements

* Hyperparameter tuning
* Feature engineering
* Model deployment (API or app)

---

## Author

Lucia Royo
