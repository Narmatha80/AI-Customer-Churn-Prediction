# AI-Based Customer Churn Prediction System

A beginner-friendly machine-learning project that estimates whether a customer may stop using a service. It includes a modern Streamlit dashboard, customer analytics, a churn-risk prediction form, and a downloadable dataset.

> **Important:** This repository uses a fully synthetic demonstration dataset. The model is for learning and portfolio demonstration only. It is not validated for real customer decisions.

## Features
- Dashboard with customer count, churn rate, and average monthly charges.
- Charts for churn distribution, churn by contract, and charges versus tenure.
- Individual churn probability prediction.
- Low-risk / high-risk category using a demonstration threshold.
- Suggested retention actions based on entered details.
- Dataset explorer with filters and CSV download.
- Accuracy, precision, recall, F1 and ROC-AUC metrics.

## Technologies
Python, Pandas, NumPy, Scikit-learn, Streamlit, Plotly, Joblib.

## Folder structure
```text
AI-Customer-Churn-Prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── customer_churn.csv
└── model/
    ├── churn_pipeline.pkl
    └── evaluation_metrics.json
```

## Run locally
Use Python 3.10 or newer.

1. Download or clone the repository:
```bash
git clone https://github.com/YOUR-USERNAME/AI-Customer-Churn-Prediction.git
cd AI-Customer-Churn-Prediction
```

2. (Optional) Create a virtual environment:
```bash
py -m venv venv
venv\Scripts\activate
```
On macOS/Linux use `python3 -m venv venv` and `source venv/bin/activate`.

3. Install dependencies:
```bash
python -m pip install -r requirements.txt
```

4. Train the model:
```bash
python train_model.py
```
The trained pipeline and evaluation metrics are saved in `model/`.

5. Run the dashboard:
```bash
streamlit run app.py
```
Open the local URL shown in the terminal, usually `http://localhost:8501`.

## How it works
1. The CSV contains customer tenure, monthly charges, contract type, internet service, support tickets, payment method, paperless billing and a churn label.
2. `train_model.py` preprocesses numeric and categorical columns and trains a Random Forest classifier.
3. The pipeline is saved using Joblib.
4. `app.py` loads the model and displays analytics and customer-level estimates.

## Dataset and limitations
The CSV contains 1,200 generated sample records. The churn label was simulated using an illustrative probability formula; it is not measured customer behavior from a real company. Holdout metrics describe only a test split of this generated data. Predictions are estimates, not facts. Do not use this demo for consequential decisions about real customers. A real deployment requires a lawful, representative dataset, validation, monitoring, and privacy and fairness review.

## Future improvements
- Evaluate on an appropriate real-world dataset.
- Compare Logistic Regression, Decision Tree and Random Forest.
- Add explainability with feature importance or SHAP.
- Add secure authentication and role-based access.
- Deploy the Streamlit application.

## Author
Narmatha
