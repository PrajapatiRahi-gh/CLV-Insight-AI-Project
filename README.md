# AI-Based Customer Lifetime Value Prediction and Business Analytics System

## Project Overview

The **AI-Based Customer Lifetime Value (CLV) Prediction and Business Analytics System** is a machine learning project that predicts customer lifetime value using historical online retail transaction data.

The project analyzes customer purchasing behaviour and uses machine learning models to estimate customer value. It also provides a Flask-based web application for individual and batch predictions.

## Objectives

- Analyze online retail transaction data.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Perform RFM (Recency, Frequency, Monetary) analysis.
- Create customer-level features.
- Train and evaluate machine learning regression models.
- Develop a Flask web application for CLV prediction.

## Dataset

**Dataset Name:** Online Retail Dataset

**Original File:** `Online Retail.xlsx`

The dataset contains online retail transaction records used for customer analysis and model development.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Flask
- HTML
- CSS
- Jupyter Notebook / Google Colab

## Machine Learning Models

The project includes:

- Gradient Boosting Regressor
- XGBoost Regressor
- Linear Regression (Baseline Model)

Models are evaluated using R² Score, RMSE, MAE and cross-validation.

## Project Features

- Customer data analysis
- RFM analysis
- Customer lifetime value prediction
- Individual customer prediction
- Batch prediction using CSV upload
- Estimated lower and upper CLV ranges
- Responsive Flask web interface

## Project Structure

```text
CLV-Insight-AI-Project/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .python-version
│
├── models/
│   ├── final_clv_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── error_margin.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   └── css/
│       └── style.css
│
└── AI_Based_Customer_Lifetime_Value_Prediction.ipynb
```

## How to Run the Project Locally

1. Clone this repository:

```bash
git clone https://github.com/PrajapatiRahi-gh/CLV-Insight-AI-Project.git
```

2. Open the project folder:

```bash
cd CLV-Insight-AI-Project
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Flask application:

```bash
python app.py
```

5. Open the following address in your browser:

```text
http://127.0.0.1:5000/
```

## Project Links

- **GitHub Repository:** https://github.com/PrajapatiRahi-gh/CLV-Insight-AI-Project
- **Live Website:** To be added after successful deployment.
- **Jupyter Notebook:** Available in this repository.

## Note

The CLV value in this project is an estimated value based on historical customer purchasing behaviour and the project's target calculation. It should not be interpreted as guaranteed future customer revenue.

## Author

**Prajapati Rahi Kanubhai**

Machine Learning Project

