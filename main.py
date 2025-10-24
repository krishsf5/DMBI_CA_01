import pandas as pd
import seaborn assns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# -----------------------------------------------------------------
# Chart 1: Class Distribution Bar Chart
# -----------------------------------------------------------------

print("--- Displaying Chart 1: Class Distribution ---")

# --- Create a sample DataFrame mimicking the data ---
no_return_count = 132000
return_count = 18000
returned_data = np.concatenate([np.zeros(no_return_count), np.ones(return_count)])
df = pd.DataFrame({'Returned': returned_data.astype(int)})

# --- Generate the bar chart ---
plt.figure(figsize=(8, 6))
ax1 = sns.countplot(x='Returned', data=df, palette='pastel')
ax1.set_title('Class Distribution (0: No Return | 1: Return)', fontsize=16)
ax1.set_xlabel('Class', fontsize=12)
ax1.set_ylabel('Frequency', fontsize=12)
ax1.set_xticklabels(['0: No Return', '1: Return'])
plt.show()


# -----------------------------------------------------------------
# Chart 2: Confusion Matrices (LogReg & XGBoost)
# -----------------------------------------------------------------

print("\n--- Displaying Chart 2a: Logistic Regression Confusion Matrix ---")

# --- Data for Logistic Regression Matrix ---
matrix_log_reg = np.array([[24338, 2062], 
                           [1080, 2520]])

# --- Plot the Logistic Regression matrix ---
plt.figure(figsize=(8, 6))
sns.heatmap(matrix_log_reg, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            cbar=False,
            annot_kws={"size": 14},
            xticklabels=['No Return', 'Return'], 
            yticklabels=['No Return', 'Return'])
plt.title('Confusion Matrix for Logistic Regression', fontsize=16)
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.show()


print("\n--- Displaying Chart 2b: XGBoost Confusion Matrix ---")

# --- Data for XGBoost Matrix ---
matrix_xgboost = np.array([[25705, 695], 
                           [432, 3168]])

# --- Plot the XGBoost matrix ---
plt.figure(figsize=(8, 6))
sns.heatmap(matrix_xgboost, 
            annot=True, 
            fmt='d', 
            cmap='Greens',
            cbar=False,
            annot_kws={"size": 14},
            xticklabels=['No Return', 'Return'], 
            yticklabels=['No Return', 'Return'])
plt.title('Confusion Matrix for XGBoost', fontsize=16)
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.show()


# -----------------------------------------------------------------
# Chart 3: Return Rate by Category Bar Chart
# -----------------------------------------------------------------

print("\n--- Displaying Chart 3: Return Rate by Product Category ---")

# --- Create a pre-aggregated DataFrame with the return rates ---
data_rates = {
    'Product Category': ['Apparel', 'Electronics', 'HomeGoods'],
    'Return Rate': [0.25, 0.10, 0.05]  # 25%, 10%, 5%
}
df_rates = pd.DataFrame(data_rates)
df_rates = df_rates.sort_values(by='Return Rate', ascending=False)

# --- Generate the bar chart ---
plt.figure(figsize=(8, 6))
ax3 = sns.barplot(
    x='Product Category', 
    y='Return Rate', 
    data=df_rates,
    palette='YlGnBu'
)

# --- Set titles and labels ---
ax3.set_title('Return Rate by Product Category', fontsize=16)
ax3.set_xlabel('Product Category', fontsize=12)
ax3.set_ylabel('Return Rate', fontsize=12)
ax3.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0)) # Format Y-axis as percentage
plt.show()