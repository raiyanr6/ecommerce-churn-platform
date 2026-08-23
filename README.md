# E-Commerce Data Engineering & AI Platform

An end-to-end **Data Engineering, Machine Learning, MLOps, and AI analytics platform** built using **Databricks, Apache Spark, Delta Lake, MLflow, and Streamlit**.

The project demonstrates how raw e-commerce data can be transformed through a modern **Medallion Architecture** into analytics-ready datasets, used to train and deploy a machine learning model for **customer churn prediction**, and accessed through interactive applications and AI-powered data exploration.

## 🚀 Live Demo

### Customer Churn Prediction App

[Open the Streamlit App](https://ecommerce-churn-platform.streamlit.app/?utm_source=chatgpt.com)

The Streamlit application allows users to enter customer information and receive a **customer churn prediction and probability score**.

---

# 📌 Project Overview

Modern organizations need reliable data platforms that can support multiple workloads, including:

* Business analytics
* Reporting
* Machine learning
* AI-powered applications
* Self-service data exploration

This project demonstrates an end-to-end architecture that combines these components into a single platform.

The overall workflow is:

```text
Raw E-Commerce Data
        │
        ▼
┌───────────────────┐
│   Bronze Layer    │
│    Raw Data       │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│   Silver Layer    │
│ Cleaned & Refined │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│    Gold Layer     │
│ Analytics-Ready   │
│ Business Tables   │
└───────────────────┘
        │
        ├──────────────────► Analytics & Dashboards
        │
        ├──────────────────► AI / Natural Language Queries
        │
        ▼
┌───────────────────┐
│ Machine Learning  │
│ Churn Prediction  │
└───────────────────┘
        │
        ▼
      MLflow
Model Tracking & Management
        │
        ▼
Databricks Model Serving
        │
        ▼
 Streamlit Prediction UI
```

---

# 🏗️ Architecture

The platform follows a modern **Lakehouse Architecture** using Databricks and Delta Lake.

```text
                  ┌─────────────────┐
                  │  E-Commerce     │
                  │    Raw Data     │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Bronze Layer    │
                  │ Raw Delta Data  │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Silver Layer    │
                  │ Cleaned &       │
                  │ Transformed     │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Gold Layer      │
                  │ Business-Ready  │
                  │ Analytics Data  │
                  └───────┬─────────┘
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
        Dashboards    ML Pipeline   AI / LLM
                          │          Analytics
                          ▼
                    MLflow Tracking
                          │
                          ▼
                  Model Registry /
                  Model Management
                          │
                          ▼
                Databricks Serving
                    Endpoint
                          │
                          ▼
                 Streamlit Web App
```

---

# 🛠️ Technology Stack

| Category         | Technologies                                |
| ---------------- | ------------------------------------------- |
| Data Platform    | Databricks                                  |
| Data Processing  | Apache Spark, PySpark                       |
| Storage          | Delta Lake                                  |
| Architecture     | Medallion Architecture                      |
| Programming      | Python, SQL                                 |
| Data Governance  | Unity Catalog                               |
| Machine Learning | Scikit-learn, Random Forest                 |
| MLOps            | MLflow                                      |
| Model Deployment | Databricks Model Serving                    |
| Analytics        | Databricks SQL Warehouse                    |
| Visualization    | Databricks Dashboards                       |
| AI Analytics     | Databricks Genie / Natural Language Queries |
| Frontend         | Streamlit                                   |

---

# 🥉 Bronze Layer — Raw Data

The Bronze layer stores the raw e-commerce data in its original form.

### Responsibilities

* Raw data ingestion
* Initial schema handling
* Data preservation
* Source data storage
* Delta table creation

The Bronze layer provides a reliable foundation for downstream transformations while preserving the original source data.

```text
Raw Data
   │
   ▼
Bronze Delta Tables
```

---

# 🥈 Silver Layer — Cleaned & Transformed Data

The Silver layer transforms raw data into a cleaner and more structured format.

### Responsibilities

* Data cleaning
* Data transformation
* Handling missing values
* Data standardization
* Feature preparation
* Data quality validation

```text
Bronze Data
     │
     ▼
Data Cleaning
     │
     ▼
Data Transformation
     │
     ▼
Silver Delta Tables
```

The Silver layer acts as the refined data layer used for downstream analytics and machine learning workloads.

---

# 🥇 Gold Layer — Business-Ready Data

The Gold layer contains curated datasets designed for:

* Business intelligence
* Analytics
* Reporting
* Machine learning
* AI-powered applications

The project includes **three Gold-layer tables** designed to provide business-ready insights from the e-commerce data.

```text
Silver Layer
      │
      ▼
Business Transformations
      │
      ▼
┌─────────────────────┐
│    Gold Tables      │
│                     │
│ • Analytics         │
│ • Customer Insights │
│ • Business Metrics  │
└─────────────────────┘
```

These curated datasets can be consumed by:

* Databricks SQL Warehouse
* Databricks Dashboards
* Machine Learning models
* AI/LLM applications

---

# 📊 Analytics & Business Intelligence

The Gold-layer datasets are exposed through **Databricks SQL Warehouse** for analytical queries.

The project supports:

* Customer analysis
* Spending analysis
* Membership analysis
* Geographic analysis
* Business performance metrics

The curated Gold tables provide a trusted analytical layer that separates business consumption from raw operational data.

---

# 🤖 Machine Learning — Customer Churn Prediction

A machine learning model was developed to predict whether a customer is likely to churn.

## Target Variable

A `churned` feature was created based on customer behaviour and engagement patterns.

The churn logic considers factors such as:

* Days since last purchase
* Customer satisfaction / average rating
* Customer activity patterns

Example logic:

```sql
CASE
    WHEN days_since_last_purchase > 30
         AND (average_rating < 4 OR average_rating IS NULL)
    THEN 1

    WHEN days_since_last_purchase > 45
    THEN 1

    ELSE 0
END AS churned
```

---

# 🔧 Feature Engineering

The machine learning pipeline uses customer and behavioural attributes including:

* Age
* Total Spend
* Items Purchased
* Average Rating
* Discount Applied
* Days Since Last Purchase
* Gender
* City
* Membership Type

Categorical variables were transformed into machine-learning-ready features using encoding techniques.

Example features include:

```text
total_spend
items_purchased
average_rating
discount_applied_flag
age
days_since_last_purchase
gender
city
membership_type
```

---

# 🌲 Machine Learning Model

The project uses a **Random Forest Classifier** to predict customer churn.

The model was trained using engineered customer features and evaluated using metrics including:

* Accuracy
* ROC-AUC

Feature importance analysis was also performed to identify the variables with the greatest influence on churn predictions.

Some of the most influential features included:

* Total Spend
* Discount Applied
* Age
* Average Rating
* Items Purchased

---

# 🔬 MLOps with MLflow

**MLflow** was used to manage and track machine learning experiments.

The MLflow workflow includes:

```text
Model Training
      │
      ▼
Log Parameters
      │
      ▼
Log Metrics
      │
      ▼
Log Model Artifact
      │
      ▼
Compare Experiments
      │
      ▼
Deploy Selected Model
```

Tracked information includes:

### Parameters

```text
n_estimators
max_depth
random_state
```

### Metrics

```text
Accuracy
ROC-AUC
```

Example experiments included different Random Forest configurations to compare model performance.

---

# 🚀 Model Deployment

The trained churn prediction model was deployed using a **Databricks Model Serving Endpoint**.

```text
User Input
     │
     ▼
Streamlit Application
     │
     ▼
Databricks Model Serving Endpoint
     │
     ▼
Random Forest Model
     │
     ▼
Churn Prediction
```

The serving endpoint allows the trained machine learning model to receive requests and generate predictions through an API.

---

# 🖥️ Streamlit Prediction Application

An interactive **Streamlit application** was developed to provide a user-friendly interface for the churn prediction model.

## 🔗 Live Application

[E-Commerce Churn Prediction Platform](https://ecommerce-churn-platform.streamlit.app/?utm_source=chatgpt.com)

### Application Workflow

```text
User Enters Customer Information
            │
            ▼
Streamlit Application
            │
            ▼
Send Request to Model Endpoint
            │
            ▼
Databricks Model Serving
            │
            ▼
Generate Prediction
            │
            ▼
Display Churn Result
```

The application enables users to:

* Enter customer attributes
* Request a churn prediction
* View whether the customer is predicted to churn
* View the churn probability generated by the model

---

# 🤖 AI-Powered Data Exploration

The project also explores AI-powered interaction with curated Gold-layer datasets.

The objective is to allow users to ask business questions using natural language instead of writing SQL manually.

The workflow follows:

```text
Business User Question
        │
        ▼
Natural Language Interface
        │
        ▼
AI / LLM Interpretation
        │
        ▼
Generate SQL Query
        │
        ▼
Databricks SQL Warehouse
        │
        ▼
Gold Tables
        │
        ▼
Business Answer
```

Example questions include:

```text
Which customers have the highest total spending?

Which city generates the most customer spending?

Which membership type has the highest average spending?

What characteristics are common among customers likely to churn?
```

This demonstrates how a modern data platform can support both traditional analytics and AI-powered data access.

---

# 🔐 Data Governance

The project uses **Unity Catalog concepts** to support centralized data governance.

Key governance concepts include:

* Data organization
* Table management
* Access control
* Metadata management
* Centralized governance

The architecture demonstrates the importance of maintaining trusted and governed datasets before exposing data to analytics, machine learning, and AI applications.

---

# 📂 Project Workflow

The complete project lifecycle follows:

```text
1. Data Ingestion
        │
        ▼
2. Bronze Layer
        │
        ▼
3. Data Cleaning
        │
        ▼
4. Silver Layer
        │
        ▼
5. Business Transformations
        │
        ▼
6. Gold Layer
        │
        ├──────────────► Analytics
        │
        ├──────────────► Dashboards
        │
        ├──────────────► AI / LLM
        │
        ▼
7. Machine Learning
        │
        ▼
8. MLflow Experiment Tracking
        │
        ▼
9. Model Deployment
        │
        ▼
10. Streamlit Application
```

---

# 🎯 Skills Demonstrated

## Data Engineering

* ETL / ELT Pipelines
* Apache Spark
* PySpark
* Databricks
* Delta Lake
* Medallion Architecture
* Bronze, Silver, and Gold Layers
* Data Transformation
* Data Quality

## Data Warehousing & Analytics

* SQL
* Databricks SQL Warehouse
* Business Metrics
* Analytics-Ready Data
* Gold-Layer Data Modeling

## Machine Learning

* Feature Engineering
* Random Forest
* Classification
* Customer Churn Prediction
* Model Evaluation
* ROC-AUC
* Feature Importance

## MLOps

* MLflow Experiment Tracking
* Parameter Logging
* Metric Logging
* Model Artifact Management
* Model Serving

## AI & Data Applications

* Natural Language Data Exploration
* AI-Powered Analytics
* Text-to-SQL Concepts
* Streamlit Application Development

---

# 🔮 Future Improvements

Potential future improvements include:

* [ ] Add automated data orchestration using Databricks Workflows or Apache Airflow
* [ ] Implement incremental data ingestion
* [ ] Add automated data quality testing
* [ ] Implement CI/CD pipelines for notebooks and machine learning models
* [ ] Add advanced model monitoring and drift detection
* [ ] Implement additional machine learning models such as XGBoost
* [ ] Add real-time data ingestion using Kafka
* [ ] Integrate a dedicated semantic layer
* [ ] Expand the AI assistant with additional business intelligence capabilities
* [ ] Add role-based access controls and enhanced governance policies

---

# 📈 Key Takeaways

This project demonstrates how modern technologies can be combined to build an end-to-end data and AI platform.

The complete solution connects:

> **Data Engineering → Data Lakehouse → Analytics → Machine Learning → MLOps → Model Deployment → AI Applications**

By implementing the Medallion Architecture and Delta Lake within Databricks, raw e-commerce data is transformed into trusted, business-ready datasets that can support multiple downstream workloads.

The project demonstrates the foundation of a modern data platform capable of supporting:

* Reliable analytics
* Business intelligence
* Machine learning
* Model deployment
* AI-powered data exploration

---

# 👨‍💻 Author

**Raiyan Rahman**

Data Engineering | Machine Learning | MLOps | AI

### Live Application

[E-Commerce Churn Prediction Platform](https://ecommerce-churn-platform.streamlit.app/?utm_source=chatgpt.com)
