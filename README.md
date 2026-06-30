# Retail Demand Forecasting System
 An end-to-end machine learning system designed to predict retail sales demand using historical data, time-series feature engineering, and regression models. The application is containerized and available as a web application via Flask.

# Live Demo
Web Application: https://retail-demand-forecasting-system-3yef.onrender.com

# Problem Statement
Optimizing inventory is a critical challenge for retail businesses. Underestimating demand leads to stockouts and lost revenue, while overestimating results in high holding costs and waste. This project addresses the issue by building an automated pipeline that leverages historical data and advanced time-series features to forecast future sales for specific store-item combinations.

# Core Features
Modular ML Pipeline: Clean separation of data ingestion, preprocessing, training, and inference scripts.

Time-Series Feature Engineering: Automated generation of lag features, rolling windows, and temporal indicators.

Input Guardrails: Validation logic to prevent predictions on invalid or non-existent store-item configurations.

Interactive Web Interface: A lightweight Flask front-end for real-time inference.

Production-Ready Deployment: Fully dockerized setup optimized for cloud hosting on Render.

# Tech Stack
Language: Python

Data & ML: Pandas, NumPy, Scikit-learn

Web Framework: Flask, HTML, CSS

DevOps & Infrastructure: Docker, Render, Git

# Features Used for Prediction
The model processes both temporal indicators and historical trend windows to generate predictions:

|**Feature**|**Type**|**Description**|
|---|-------------|-----------------------|
|store / item|Categorical|Unique identifiers for locations and products
|year / month / day|Temporal|Exact calendar date components
|day_of_week / week_of_year|Temporal|Periodicity indicators (e.g., day of week 0-6)
|quarter / is_weekend|Temporal|Business quarter and weekend binary flags
|lag_1 / lag_7 / lag_30|Historical|Historical sales figures from 1, 7, and 30 days prior
|rolling_mean_7 / rolling_mean_30|Moving Average|Smooth rolling average sales across 7-day and 30-day windows


# Project Structure

```text
Retail-Demand-Forecasting/
│
├── artifacts/
│   ├── feature_data.csv
│   └── model.pkl
│    
│
├── src/
│   ├── components/
│   ├── pipeline/
│   ├── exception.py
│   ├── evaluation.py
│   ├── logger.py
│   └── utils.py
│
├── templates/
│   └── home.html
│
├── app.py
├── Dockerfile
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```
# Getting Started Locally

### 1. Clone the repository:
```
git clone git clone https://github.com/your-username/Retail-Demand-Forecasting.git
cd Retail-Demand-Forecasting
```

### 2. Dataset Setup
The dataset for this project is not included in the repository due to file size constraints.

Download the source data directly from :
    https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data

Create a notebooks/data/ directory in your project root if it does not exist.

Place the downloaded train.csv file into that directory:

### 3. Installation & Execution:

Install the required dependencies:
```
pip install -r requirements.txt
```
Initialize the local Flask server:
```
python app.py
```
Access the application in your browser at:

```
http://127.0.0.1:5000
```

# System Showcase

### Home Page
![Home Page](screenshots/homepage.png)

### Prediction Result
![Prediction Result](screenshots/prediction.png)

### Deployment
![Deployment](screenshots/deployment.png)

# Author
**Rehan Khan** --> [GitHub](https://github.com/rehankhan2815) | [LinkedIn](https://www.linkedin.com/in/rehan-khan-45b768338?utm_source=share_via&utm_content=profile&utm_medium=member_android)

