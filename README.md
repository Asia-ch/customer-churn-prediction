# Customer Churn Prediction Using Machine Learning

## Project Overview

This project develops an end-to-end Machine Learning application to predict whether a telecommunications customer is likely to leave the company (customer churn).

The application uses Logistic Regression to predict customer churn and SHAP (SHapley Additive exPlanations) to explain which features influence individual predictions.

A Streamlit web application allows users to enter customer information and receive churn predictions.

## Project Objectives

- Understand customer churn through Exploratory Data Analysis (EDA).
- Clean and preprocess customer data.
- Train and evaluate different Machine Learning models.
- Compare model performance using classification metrics.
- Select an appropriate prediction threshold.
- Explain predictions using SHAP.
- Deploy the model through a Streamlit application.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset

**Dataset:** Telco Customer Churn

The dataset contains 7,043 customer records and 21 columns.

The target variable is `Churn`:

- `Yes`: Customer left the company.
- `No`: Customer stayed with the company.

The `customerID` column was excluded from model training because it is an identifier rather than a useful predictive feature.

## Machine Learning Models

The following models were evaluated:

1. Baseline Model
2. Logistic Regression
3. Random Forest
4. Tuned Random Forest

Logistic Regression was selected for the Streamlit application using a 30% prediction threshold because it achieved the highest Recall and F1-score among the compared models.

## Model Performance

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 73.46% | 0.00% | 0.00% | 0.00% | 0.500 |
| Logistic Regression (50%) | 80.55% | 65.72% | 55.88% | 60.40% | 0.842 |
| Logistic Regression (30%) | 74.95% | 51.93% | 75.40% | 61.50% | 0.842 |
| Random Forest | 78.64% | 62.54% | 48.66% | 54.74% | 0.819 |
| Tuned Random Forest | 80.70% | 67.23% | 53.21% | 59.40% | 0.839 |

### Why was the 30% threshold selected?

The 30% threshold provides higher Recall and F1-score for identifying customers who may churn.

This helps the business identify more potentially lost customers, although it also produces more false-positive predictions.

## Explainable AI with SHAP

SHAP was implemented to understand individual customer predictions.

The application displays:

- Top 10 influential features.
- SHAP values.
- Absolute SHAP values.
- Whether each feature pushes the prediction towards or away from churn.
- A horizontal feature influence chart.

SHAP explanations describe model associations and do not establish cause-and-effect relationships.

## Streamlit Application Features


## Application Screenshots

### 1. Application Overview

![Application Overview](assets/app_overview.jpeg)

### 2. Customer Churn Prediction

![Churn Prediction](assets/churn_prediction.jpeg)

### 3. SHAP Explanation

![SHAP Explanation](assets/shap_explanation.jpeg)


- Customer information input form.
- Customer churn prediction (Yes/No).
- Churn probability display.
- Selected prediction threshold.
- Individual customer SHAP explanation.
- Feature influence table.
- Horizontal feature influence chart.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   ├── preprocessor.pkl
│   ├── threshold.pkl
│   └── shap_explainer.pkl
│
├── customer_churn.ipynb
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 5. Open the application

Visit:

```text
http://localhost:8501
```

## How to Use the Application

1. Open the Streamlit application.
2. Enter customer numerical information.
3. Select customer service and account details.
4. Submit the customer information.
5. View the churn prediction and probability.
6. Explore the SHAP explanation and feature influence chart.

## Important Notes

- The model was trained using the Telco Customer Churn dataset.
- The selected model is Logistic Regression.
- The selected classification threshold is 30%.
- Predictions are estimates and are not guarantees of future customer behavior.
- Model and preprocessing files must be available in the `models/` directory.

## Future Improvements

- Deploy the application online.
- Improve model performance through additional experiments.
- Add customer retention recommendations.
- Improve the user interface.
- Monitor model performance with new customer data.

## Author

Machine Learning Project Portfolio

**Project:** End-to-End Customer Churn Prediction Using Machine Learning and Streamlit