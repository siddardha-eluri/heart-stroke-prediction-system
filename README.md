# ❤️ Heart Stroke Prediction System

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-CatBoost-orange?style=for-the-badge)
![Explainable AI](https://img.shields.io/badge/Explainable_AI-SHAP_%7C_LIME-purple?style=for-the-badge)
![Frontend](https://img.shields.io/badge/Frontend-HTML_%7C_CSS-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![Backend](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

---

## 🌐 Live Demo

🚀 **[Click Here to Access the Live Application](https://strokeprediction-frontend-4zc4.vercel.app/)**

## 🌟 Overview

**Heart Stroke Prediction System** is a Machine Learning-based application designed to assess an individual's potential heart stroke risk using health-related input parameters.

Built using Python, HTML, CSS and the powerful **CatBoost algorithm**, this application predicts potential stroke risk and integrates Explainable AI techniques such as **SHAP and LIME** to interpret the model's predictions.

Unlike traditional prediction systems that provide only a result, this application identifies the major health factors influencing an individual's prediction and explains how each feature contributes to the final outcome.

## 🎯 Key Features

- 🧠 **Machine Learning Prediction** - CatBoost-based classification for heart stroke risk assessment.
- ❤️ **Risk Assessment** - Evaluates health-related parameters to estimate potential stroke risk.
- 🔍 **SHAP Explainability** - Identifies important features and their contributions to predictions.
- 🎯 **LIME Explainability** - Explains individual predictions by showing the influence of input features.
- 📊 **Feature Contribution Analysis** - Identifies which health factors contribute most to the predicted risk.
- 💻 **User-Friendly Interface** - Simple interface for entering health information and viewing results.
- ⚡ **Automated Prediction** - Processes user inputs and generates prediction results.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| HTML5 | Frontend development |
| CSS3 | Interface styling |
| FastAPI | Backend API |
| CatBoost | Machine Learning algorithm |
| SHAP | Feature contribution analysis |
| LIME | Individual prediction explanations |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning utilities |

## 🤖 Machine Learning Algorithm – CatBoost

**CatBoost (Categorical Boosting)** is a gradient boosting algorithm used for classification and regression problems.

In this project, CatBoost analyzes health-related parameters and identifies patterns associated with potential heart stroke risk.

**Why CatBoost?**

- Efficient handling of categorical features.
- Powerful gradient boosting technique.
- Effective for structured and tabular datasets.
- Supports classification-based prediction.
- Compatible with SHAP-based model interpretation.

## 🔬 Explainable Artificial Intelligence (XAI)

A major highlight of this project is its integration of Explainable AI, which helps users understand not only the prediction but also the reasons behind it.

### 1. 🔍 SHAP – SHapley Additive exPlanations

SHAP explains how individual input features contribute to a model's prediction.

**Key functionalities:**
- Identifies important health-related features.
- Explains the influence of each feature.
- Provides global feature importance.
- Supports individual prediction explanations.

### 2. 🎯 LIME – Local Interpretable Model-Agnostic Explanations

LIME explains individual predictions by approximating the model's behaviour around a particular input instance.

**Key functionalities:**
- Explains why a particular prediction was generated.
- Highlights influential input features.
- Shows the contribution of individual features.
- Makes complex predictions easier to understand.

### 💡 SHAP vs LIME

| SHAP | LIME |
|---|---|
| Uses Shapley values to explain feature contributions | Uses local interpretable approximations |
| Supports global and local explanations | Primarily focuses on individual predictions |
| Helps understand overall model behaviour | Helps understand specific predictions |

**Together, SHAP and LIME provide greater transparency and interpretability to the machine learning prediction process.**

## ⚙️ System Workflow

```text
       User Health Information
                 |
                 ▼
         Data Preprocessing
                 |
                 ▼
        Trained CatBoost Model
                 |
                 ▼
         Stroke Risk Prediction
                 |
          ┌──────┴──────┐
          ▼             ▼
         SHAP           LIME
          |             |
          ▼             ▼
    Feature Analysis  Local Analysis
          |             |
          └──────┬──────┘
                 |
                 ▼
       Prediction Explanation
                 |
                 ▼
          Results Dashboard
```

## 📂 Project Structure

```text
heart-stroke-prediction-system/
│
├── backend/
│   └── app/
│       └── main.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The above is a representative structure. Refer to the actual repository for all project files.*

## 🚀 Installation and Setup

Follow these steps to run the project locally.

### Prerequisites

- Python 3.11 or later
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/siddardha-eluri/heart-stroke-prediction-system.git
```

### Step 2: Navigate to the Project Directory

```bash
cd heart-stroke-prediction-system
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Start the Backend

Open the first terminal in the main project directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend: http://127.0.0.1:8000

API Documentation: http://127.0.0.1:8000/docs

### Step 7: Start the Frontend

Open a second terminal in the main project directory:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory .\frontend
```

Frontend: http://127.0.0.1:5500

**Note:** Ensure all required trained model files and runtime assets are available before running the application.

## 📊 Project Highlights

| Component | Functionality |
|---|---|
| CatBoost | Heart stroke risk prediction |
| SHAP | Feature importance and contribution analysis |
| LIME | Individual prediction interpretation |
| FastAPI | Backend API processing |
| HTML & CSS | Frontend interface |

## 🔮 Future Enhancements

- Integration of additional machine learning algorithms.
- Advanced health analytics dashboard.
- Enhanced prediction visualization.
- Detailed downloadable prediction reports.
- Improved model evaluation and explainability.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Its predictions are based on machine learning models and should not be considered a medical diagnosis or a substitute for professional medical advice.

Always consult a qualified healthcare professional for medical evaluation and treatment decisions.

## 👨‍💻 Author

**Siddardha Eluri**

- GitHub: [siddardha-eluri](https://github.com/siddardha-eluri)
- Project Repository: [Heart Stroke Prediction System](https://github.com/siddardha-eluri/heart-stroke-prediction-system)
- Live Application: [Try the Project](https://strokeprediction-frontend-4zc4.vercel.app/)

---

⭐ If you find this project interesting, consider giving this repository a star!

**Built with ❤️ using Python, Machine Learning and Explainable AI.**
