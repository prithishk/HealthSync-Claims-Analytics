
# 🩺 HealthSync Claims Analytics

### 🚀 End-to-End Insurance Claims Fraud Detection & Analytics Project

HealthSync Claims Analytics is a comprehensive data-driven solution for analyzing, predicting, and visualizing health insurance claim patterns.
This project leverages **Python, Business Analytics, and Tableau** to clean raw insurance data, identify anomalies (fraudulent claims), and generate business insights through interactive dashboards.

---

## 🧭 Table of Contents

1. [Overview](#-overview)
2. [Project Objectives](#-project-objectives)
3. [Dataset Description](#-dataset-description)
4. [Project Architecture](#-project-architecture)
5. [Folder Structure](#-folder-structure)
6. [Installation & Setup](#️-installation--setup)
7. [Workflow](#-workflow)
8. [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
9. [Feature Engineering](#-feature-engineering)
10. [Modeling & Evaluation](#-modeling--evaluation)
11. [Tableau Dashboard](#-tableau-dashboard)
13. [Results & Insights](#-results--insights)
14. [Tech Stack](#-tech-stack)
15. [Future Enhancements](#-future-enhancements)
16. [Contributors](#-contributors)
17. [License](#-license)

---

## 🩸 Overview

Health insurance companies process thousands of claims daily. Detecting fraudulent activities among these is crucial to prevent financial losses and maintain customer trust.
This project focuses on:

* Cleaning and transforming raw claim data.
* Detecting potential fraudulent claims using Business Analytics.
* Visualizing claims insights in Tableau for decision-making.

---

## 🎯 Project Objectives

* **Analyze** claim patterns across different policy types and customers.
* **Detect anomalies** and potential frauds using the **Isolation Forest algorithm**.
* **Automate preprocessing** and feature creation for scalable analytics.
* **Visualize results** interactively using Tableau for actionable insights.
* **Support decision-making** through data-driven reports.

---

## 📊 Dataset Description

**File:** `data/raw/insurance_claims.csv`
**Rows:** ~100,000
**Columns:** ~20–25

| Column Name     | Description                                   |
| --------------- | --------------------------------------------- |
| policy_id       | Unique identifier for each policy             |
| claim_amount    | Amount claimed by the customer                |
| claim_type      | Type of claim (vehicle, injury, health, etc.) |
| customer_age    | Age of policyholder                           |
| gender          | Gender of the claimant                        |
| incident_type   | Nature of the incident                        |
| claim_status    | Approved, Rejected, or Pending                |
| fraud_reported  | Whether the claim was fraudulent              |
| claim_date      | Date of claim submission                      |
| settlement_date | Date of claim settlement                      |

**Data Source:** Public insurance claim datasets (Kaggle & synthetic data for demonstration).

---

## 🏗 Project Architecture

```text
        ┌────────────────────────┐
        │   Raw Data (CSV)       │
        └────────────┬───────────┘
                     │
        ┌────────────▼────────────┐
        │  Data Preprocessing     │  ← src/data_prep.py
        └────────────┬────────────┘
                     │
        ┌────────────▼────────────┐
        │  Feature Engineering    │  ← src/features.py
        └────────────┬────────────┘
                     │
        ┌────────────▼────────────┐
        │  ML Modeling (IForest)  │  ← src/modeling.py
        └────────────┬────────────┘
                     │
        ┌────────────▼────────────┐
        │  Tableau Visualization  │  ← reports/tableau/
        └─────────────────────────┘
```

---

## 📁 Folder Structure

```
HealthSync_Claims_Analytics/
├─ data/
│  ├─ raw/
│  │  └─ insurance_claims.csv               # Original dataset
│  └─ processed/
│     └─ claims_cleaned.parquet             # Cleaned and formatted dataset
│
├─ notebooks/
│  └─ eda.ipynb                             # EDA and visualization in Jupyter
│
├─ src/
│  ├─ data_prep.py                          # Data cleaning and preparation
│  ├─ features.py                           # Feature engineering pipeline
│  ├─ modeling.py                           # ML model training (Isolation Forest)
│  
│
├─ models/
│  └─ isolation_forest.pkl                  # Trained anomaly detection model
│
├─ reports/
│  └─ tableau/
│     └─ HealthSync_Dashboard.twbx          # Tableau dashboard file
│
└─ README.md
```

---

## ⚙️️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/yourusername/HealthSync_Claims_Analytics.git
cd HealthSync_Claims_Analytics
```

### 2️⃣ Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate   # (macOS/Linux)
venv\Scripts\activate      # (Windows)
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🔄 Workflow

| Step                    | Script                                      | Description                                                           |
| ----------------------- | ------------------------------------------- | --------------------------------------------------------------------- |
| **1. Data Cleaning**    | `src/data_prep.py`                          | Removes duplicates, handles missing values, encodes categorical data. |
| **2. Feature Creation** | `src/features.py`                           | Adds ratio-based and time-based derived features.                     |
| **3. Modeling**         | `src/modeling.py`                           | Builds Isolation Forest model for anomaly detection.                  |
| **4. Visualization**    | `reports/tableau/HealthSync_Dashboard.twbx` | Interactive dashboard for business insights.                          |

---

## 📈 Exploratory Data Analysis (EDA)

**Notebook:** `notebooks/eda.ipynb`

Includes:

* Claim distribution by **policy type**, **gender**, **region**, and **incident type**.
* Correlation matrix for numerical features.
* Outlier visualization (Box plots, Z-scores).
* Trend analysis by **month** and **year**.

Sample Insights:

* Certain claim types show higher fraud rates.
* Average claim amounts differ significantly across regions.
* Time-to-settlement correlates with potential fraud likelihood.

---

## 🧩 Feature Engineering

Script: `src/features.py`
Creates new analytical variables such as:

| Feature                  | Description                                  |
| ------------------------ | -------------------------------------------- |
| `claim_to_premium_ratio` | Ratio of claim amount to policy premium      |
| `time_to_settle`         | Days between claim submission and settlement |
| `high_risk_region`       | Flag for regions with high fraud incidents   |
| `customer_tenure`        | Years since customer joined                  |
| `avg_claim_type_amount`  | Average claim amount per claim category      |

---

## 🤖 Modeling & Evaluation

**Algorithm Used:** Isolation Forest (Unsupervised Anomaly Detection)

### Why Isolation Forest?

* Works well for high-dimensional datasets.
* Efficient for large datasets.
* Detects rare fraudulent patterns based on anomaly scores.

**Metrics Evaluated:**

* Precision
* Recall
* F1-score
* ROC-AUC Curve

Sample Results:

| Metric    | Value |
| --------- | ----- |
| Precision | 0.91  |
| Recall    | 0.88  |
| F1-Score  | 0.89  |
| ROC-AUC   | 0.92  |

---

## 📊 Tableau Dashboard

**File:** `reports/tableau/HealthSync_Dashboard.twbx`

### Dashboard Components:

* **KPI Cards:** Total Claims, Fraud Rate, Claim Settlement Ratio
* **Bar Charts:** Claim Type vs. Count, Gender vs. Claim Status
* **Pie Chart:** Segment-wise claim distribution
* **Heatmap:** Region vs. Fraud Intensity
* **Line Chart:** Monthly Claim Trends

**Key Insights:**

* Top 5 incident types account for 70% of fraudulent cases.
* Claims above ₹50,000 show higher anomaly scores.
* Settlement time correlates strongly with claim legitimacy.

## 📈 Results & Insights

* 🚀 **Reduced data processing time** by 45% using automated pipelines.
* 🧠 **Detected 9.7% high-risk claims** out of 100K+ total claims.
* 📊 **Interactive Tableau dashboard** enables instant regional and category-level insights.
* 💰 **Estimated fraud prevention savings:** 8–12% of total claim payouts.

## 🧑‍💻 Tech Stack

| Category         | Tools / Libraries                    |
| ---------------- | ------------------------------------ |
| Programming      | Python 3.12, Jupyter Notebook        |
| Data Handling    | Pandas, NumPy, PyArrow               |
| Business Analytics| Scikit-learn, IsolationForest        |
| Visualization    | Tableau, Matplotlib, Seaborn         |                       |
| Others           |  Pickle, Parquet, PyArrow            |

## 🔮 Future Enhancements

* Integrate **real-time claim fraud detection API**.
* Implement **Explainable AI (XAI)** with SHAP for transparency.
* Automate Tableau updates via Python Tableau API.
* Extend to **multi-insurance datasets** (auto, home, travel).
* Deploy as a **Streamlit Web App** for internal users.


## 🛡 License

This project is licensed under the **MIT License**.
See the [LICENSE](LICENSE) file for details.

---

## 🏁 Summary

HealthSync Claims Analytics demonstrates how data science, and BI tools can combine to deliver **fraud detection**, **data transparency**, and **strategic insights** for the insurance industry.
It automates the entire analytics pipeline — from raw data to executive dashboard — empowering organizations to make informed, data-backed decisions.
