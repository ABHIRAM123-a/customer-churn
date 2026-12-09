# customer-churn
# Customer Churn Prediction App

A machine learning web app that predicts whether a telecom customer is likely to **churn** (leave the service), built with Python, scikit-learn and Streamlit.

Enter a customer's age, gender, tenure and monthly charge, click **Predict!**, and the app returns **Churn** or **No Churn**.

## Features

- Interactive Streamlit interface with number inputs and a gender selector
- Pre-trained Random Forest classifier loaded with `joblib`
- Inputs scaled with the same `StandardScaler` used during training
- Full data analysis and model comparison in a Jupyter notebook

## Tech Stack

- **Language:** Python 3
- **ML:** scikit-learn (Random Forest, Logistic Regression, KNN, SVM, Decision Tree)
- **Data:** pandas, NumPy, Matplotlib
- **App:** Streamlit
- **Model persistence:** joblib

## Project Structure

```
customer-churn/
├── app.py                    # Streamlit web app
├── notebook.ipynb            # EDA, preprocessing, model training and tuning
├── customer_churn_data.csv   # Dataset (1,000 customers)
├── model.pkl                 # Trained Random Forest model
├── scaler.pkl                # Fitted StandardScaler
├── requirements.txt          # Python dependencies
└── README.md
```

## Dataset

`customer_churn_data.csv` contains 1,000 customers with these columns:

| Column | Description |
|---|---|
| CustomerID | Unique customer ID |
| Age | Customer age |
| Gender | Male / Female |
| Tenure | Months with the company |
| MonthlyCharges | Monthly bill amount |
| ContractType | Month-to-Month / One-Year / Two-Year |
| InternetService | DSL / Fiber Optic / none |
| TotalCharges | Total amount billed |
| TechSupport | Yes / No |
| Churn | Target: Yes / No |

The model uses four features: **Age, Tenure, Gender, MonthlyCharges**.

## Methodology

1. **Data cleaning:** checked missing values and duplicates, filled missing `InternetService` values
2. **Exploratory analysis:** churn distribution, correlations, and average charges, tenure and age by churn status and contract type
3. **Preprocessing:** encoded gender as `Male = 1, Female = 0`, mapped `Churn` to 1/0, 80/20 train-test split (`random_state=42`), standardised features with `StandardScaler`
4. **Modelling:** trained and tuned several classifiers with `GridSearchCV` (5-fold):
   - Logistic Regression
   - K-Nearest Neighbors
   - Support Vector Machine
   - Decision Tree
   - Random Forest (**final model**)
5. **Deployment:** saved the scaler and model with `joblib` and served them through Streamlit

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ABHIRAM123-a/customer-churn.git
cd customer-churn
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

If `streamlit` is not found, use `python3 -m streamlit run app.py`. The app opens at `http://localhost:8501`.

> **Note:** run the app with `streamlit run`, not `python app.py`.

## Limitations

- The dataset is **heavily imbalanced**: about 88% of customers are labelled as churned. Plain accuracy is therefore misleading, and the model tends to predict "Churn" for most inputs.
- Future improvements: handle class imbalance (class weights, SMOTE, or resampling), evaluate with precision, recall, F1 and ROC-AUC, and use more features such as contract type and tech support.

## Author

**Abhiram**
GitHub: [@ABHIRAM123-a](https://github.com/ABHIRAM123-a)
