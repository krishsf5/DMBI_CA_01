# E-commerce Product Return Rate Prediction and Root Cause Analysis

A comprehensive data science project that applies machine learning and data mining techniques to predict the likelihood of an e-commerce product being returned and to identify the root causes of returns. This repository demonstrates a full analysis pipeline, from data preprocessing and balancing to model training, evaluation, and business insight generation.

## Project Overview

This project addresses the critical business challenge of product returns, which significantly impact revenue and logistics. Using a synthetic e-commerce dataset with a **moderate class imbalance (12% returns)**, we explore supervised classification to build a predictive model and frequent pattern mining to uncover actionable insights. The analysis is designed to provide a "what" (prediction) and a "why" (root cause) for product returns.

## Methodology

The project is structured into distinct modules, each addressing a key stage of the data science lifecycle.

### 1. Data Exploration and Preprocessing

The initial phase involves a thorough Exploratory Data Analysis (EDA) to understand the dataset's features and the moderate class imbalance. The preprocessing pipeline includes:

* **Feature Encoding:** `OneHotEncoder` is used to convert categorical features (like `CategoryID`) into a machine-readable format.
* **Feature Scaling:** `StandardScaler` is applied to numerical features (`Price`, `DeliveryTimeDays`) to normalize their range and ensure equal contribution.
* **Data Balancing:** **SMOTE** (Synthetic Minority Over-sampling Technique) is used exclusively on the *training set* to create a balanced 50/50 distribution, preventing model bias towards the majority (non-return) class.

### 2. Supervised Classification

Predictive models are trained to classify transactions as either "Return" or "No Return." The following algorithms are implemented and evaluated:

* **Logistic Regression:** A linear model used as a performance baseline.
* **XGBoost Classifier:** A powerful gradient-boosting ensemble model that captures complex, non-linear patterns, emerging as the optimal classifier in this analysis.

Model performance is evaluated using metrics suitable for imbalanced data, with a primary focus on the **F1-Score**, **Precision**, and **Recall** for the minority (Return) class.

### 3. Frequent Pattern Mining (Root Cause Analysis)

To uncover actionable, human-readable insights, the **Apriori algorithm** is applied to a discretized version of the dataset. This technique generates association rules that identify patterns frequently associated with return behavior.

* **Example Rule:** `{'CategoryID'='Apparel', 'HasSizeChart'='No'} -> {'Returned'='Yes'}` (Confidence: 78%)

This module translates model findings into clear business strategies.

### 4. Business Intelligence and Visualization

This module focuses on translating analytical findings into business intelligence. Key visualizations are generated to highlight patterns, including:

* **Class Distribution:** A bar chart showing the initial class imbalance.
* **Confusion Matrices:** To visually assess the performance (True Positives, False Negatives, etc.) of each model.
* **Feature Importance:** A plot from the XGBoost model showing the top drivers of returns.
* **Return Rate by Category:** An aggregate bar chart to identify high-risk product categories.

## Key Results

* **Model Performance:** The **XGBoost Classifier** significantly outperformed the baseline, achieving a high **F1-Score of 85%** for the "Return" class on the unseen test set.
* **Actionable Insights:** The analysis revealed that `DeliveryTimeDays` and `HasSizeChart` were critical predictors. The Apriori algorithm found a high-confidence rule linking **Apparel items without a size chart** directly to a high probability of return.
* **Hybrid Approach:** The project demonstrates that combining predictive modeling (XGBoost) with pattern mining (Apriori) provides a complete business solution: a tool to **flag high-risk orders** in real-time and the **root cause insights** needed to fix the underlying problems (e.g., "Add size charts to all apparel").

## Setup and Usage

To replicate this analysis, please follow the steps below.

### Prerequisites

* Python 3.10 or higher
* pip (Python package installer)
* Jupyter Notebook or JupyterLab

### Installation

1.  Clone the repository:
    ```bash
    git clone [https://github.com/](https://github.com/)[Your-Username]/E-commerce-Return-Prediction.git
    cd E-commerce-Return-Prediction
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

**(Optional) `requirements.txt` content:**
### Running the Analysis

1.  Place your dataset (e.g., `ecommerce_data.csv`) inside a `data/` directory.
2.  Launch Jupyter Notebook from your terminal:
    ```bash
    jupyter notebook
    ```
3.  Open the `Product_Return_Analysis.ipynb` notebook and run the cells sequentially to see the full analysis.
