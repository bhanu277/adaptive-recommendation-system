# Adaptive Recommendation System

## Overview

Adaptive Recommendation System is an end-to-end machine learning and deep learning project that generates personalized recommendations based on user interaction history.

The system combines:

* Machine Learning
* Deep Learning
* Concept Drift Detection
* FastAPI Backend
* Streamlit Dashboard

to simulate a real-world recommendation engine.

---

## Features

### Data Generation

* Synthetic User Dataset
* Synthetic Item Dataset
* Synthetic Interaction Dataset
* 100,000 User Interactions

### Concept Drift

* User Interest Changes
* Drift Event Generation
* Drifted Interaction Dataset
* Drift Detection Module

### Machine Learning

* Baseline Recommender
* Weighted Recommender
* Session-Based Recommender
* XGBoost Ranking Model

### Deep Learning

* Item Embeddings
* User Embeddings
* LSTM Recommendation Model
* Transformer Recommendation Model

### Backend

* FastAPI REST API
* User Recommendation Endpoint
* Item Recommendation Endpoint
* Health Monitoring Endpoint

### Frontend

* Streamlit Dashboard
* User-Based Recommendations
* Model Performance Visualization
* Project Statistics Dashboard

---

## Project Architecture

User Interaction History

↓

LSTM Model

↓

Predicted Interest Category

↓

Recommendation Engine

↓

Recommended Items

↓

FastAPI

↓

Streamlit Dashboard

---

## Dataset

### Users

* Total Users: 1000

### Items

* Total Items: 5000

### Categories

* Tech
* Food
* Travel
* Movies
* Sports
* Finance
* Gaming
* Music
* Education
* Fashion
* Love
* Romance
* Relationships

### Interactions

* Total Interactions: 100000

---

## Concept Drift Simulation

The project simulates changing user preferences over time.

Examples:

* Travel → Finance
* Movies → Gaming
* Love → Relationships

Generated Drift Events:

* Total Drift Events: 402

---

## Deep Learning Results

| Model       | Accuracy |
| ----------- | -------- |
| LSTM        | 30.34%   |
| Transformer | 29.74%   |

Best Performing Model:

**LSTM**

---

## API Endpoints

### Home

```http
GET /
```

### Health Check

```http
GET /health
```

### Categories

```http
GET /categories
```

### Predict User Interest

```http
GET /recommend/{user_id}
```

Example:

```http
GET /recommend/25
```

### Recommend Items

```http
GET /recommend-items/{user_id}
```

Example:

```http
GET /recommend-items/25
```

---

## Streamlit Dashboard

Features:

* User ID Selection
* Personalized Recommendations
* Predicted Interest Category
* Model Comparison
* Project Statistics
* Concept Drift Statistics

Run Dashboard:

```bash
streamlit run frontend/app.py
```

---

## Installation

Clone Repository:

```bash
git clone <repository-url>
```

Create Virtual Environment:

```bash
python -m venv venv
```

Activate Environment:

```bash
venv\Scripts\activate
```

Install Dependencies:

```bash
pip install -r requirements.txt
```

---

## Run FastAPI

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## Run Streamlit

```bash
streamlit run frontend/app.py
```

Open:

```text
http://localhost:8501
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost
* PyTorch
* FastAPI
* Streamlit

---

## Future Improvements

* Real-Time Drift Detection
* Online Learning
* Collaborative Filtering
* Hybrid Recommendation Models
* Cloud Deployment
* Docker Support

---

## Author

Bhanu Vaishnav

Adaptive Recommendation System

Machine Learning + Deep Learning + FastAPI + Streamlit
