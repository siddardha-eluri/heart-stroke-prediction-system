# ❤️ Heart Stroke Prediction System

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge\&logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Machine%20Learning-CatBoost-orange?style=for-the-badge](https://img.shields.io/badge/Machine%20Learning-CatBoost-orange?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Explainable%20AI-SHAP%20%7C%20LIME-purple?style=for-the-badge](https://img.shields.io/badge/Explainable%20AI-SHAP%20%7C%20LIME-purple?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS-E34F26?style=for-the-badge&logo=html5&logoColor=white](https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS-E34F26?style=for-the-badge\&logo=html5\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge\&logo=fastapi\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/License-MIT-green?style=for-the-badge](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)" />
\</p>

## 🌐 Live Demo

\<p align="center">   \<a href="[https://strokeprediction-eta.vercel.app/](https://strokeprediction-eta.vercel.app/)">     \<img src="[https://img.shields.io/badge/🚀%20LIVE%20APPLICATION-Visit%20Project-brightgreen?style=for-the-badge](https://img.shields.io/badge/🚀%20LIVE%20APPLICATION-Visit%20Project-brightgreen?style=for-the-badge)" />   \</a> \</p>

**Heart Stroke Prediction System** is a Machine Learning-based application designed to assess an individual's potential heart stroke risk using health-related input parameters. It uses the powerful **CatBoost algorithm** to generate predictions and integrates Explainable AI techniques such as **LIME and SHAP** to interpret the model's decisions.

The system goes beyond simply predicting risk. It identifies the major health factors influencing an individual's prediction and explains how each feature contributes to the final result, providing greater transparency and interpretability.

---

## 🌟 Overview

The application combines Machine Learning and Explainable Artificial Intelligence (XAI) to provide an interpretable heart stroke risk assessment.

Unlike traditional prediction systems that provide only a result, this application helps users understand:

- Whether the submitted health parameters indicate a potential stroke risk.
- Which health factors contribute most significantly to the prediction.
- How individual input features influence the model's output.
- Why the machine learning model produces a particular prediction.

## 🎯 Key Features

- 🧠 **Machine Learning Prediction:** Uses the CatBoost classification algorithm for heart stroke risk assessment.

- 📊 **Risk Assessment:** Evaluates health-related input parameters and generates a prediction.

- 🔍 **SHAP Explainability:** Identifies the most influential features and explains their contribution to model predictions.

- 🎯 **LIME Explainability:** Provides instance-level explanations showing how individual features influence a specific prediction.

- 📈 **Feature Contribution Analysis:** Highlights the factors that positively or negatively influence the predicted outcome.

- 💻 **Interactive User Interface:** Provides a simple and user-friendly interface for entering health information and viewing prediction results.

- ⚡ **Automated Prediction:** Processes user inputs through the trained machine learning model and returns prediction results.

## 🛠️ Technology Stack

| Technology   | Purpose                                    |
| ------------ | ------------------------------------------ |
| Python       | Core programming language                  |
| HTML5        | Frontend structure                         |
| CSS3         | User interface styling                     |
| FastAPI      | Backend API development                    |
| CatBoost     | Machine Learning classification            |
| SHAP         | Global and individual feature explanations |
| LIME         | Local prediction interpretability          |
| Pandas       | Data manipulation and preprocessing        |
| NumPy        | Numerical computations                     |
| Scikit-learn | Machine Learning utilities                 |

## 🤖 Machine Learning Algorithm – CatBoost

**CatBoost (Categorical Boosting)** is a gradient boosting algorithm used for classification and regression tasks.

In this project, CatBoost is used to analyze health-related parameters and identify patterns associated with heart stroke risk.

### Why CatBoost?

- Efficient handling of categorical features.
- Powerful gradient boosting approach.
- Effective performance on structured and tabular datasets.
- Supports classification-based prediction tasks.
- Provides compatibility with SHAP-based model interpretation.

## 🔬 Explainable Artificial Intelligence (XAI)

One of the major highlights of this project is its integration of Explainable AI.

The system uses two explanation techniques:

### 1. SHAP – SHapley Additive exPlanations

SHAP explains the contribution of individual features to the model's prediction.

**Key capabilities:**

- Identifies important health-related features.
- Explains how each feature influences predictions.
- Provides global feature importance analysis.
- Supports individual prediction explanations.

### 2. LIME – Local Interpretable Model-Agnostic Explanations

LIME explains individual predictions by approximating the model's behaviour around a specific input instance.

**Key capabilities:**

- Explains why a particular prediction was generated.
- Highlights important input features for an individual prediction.
- Shows the direction and contribution of influential features.
- Makes complex machine learning predictions easier to understand.

### 💡 Why use both SHAP and LIME?

| SHAP                                                | LIME                                                           |
| --------------------------------------------------- | -------------------------------------------------------------- |
| Explains feature contributions using Shapley values | Explains predictions using a local interpretable approximation |
| Supports global and local explanations              | Primarily focuses on individual predictions                    |
| Helps understand overall model behaviour            | Helps understand a particular prediction                       |

Together, SHAP and LIME improve model transparency and help users understand the factors influencing their predicted risk.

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
          ┌───────┴────────┐
          ▼                ▼
        SHAP              LIME
          |                |
          ▼                ▼
    Feature Importance  Local Explanation
          |                |
          └───────┬────────┘
                  |
                  ▼
       Prediction & Explanation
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

*Note: Update this structure if your actual project contains additional files or folders.*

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

Open a terminal in the main project directory and execute:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend URL:

`http://127.0.0.1:8000`

API Documentation:

`http://127.0.0.1:8000/docs`

### Step 7: Start the Frontend

Open another terminal in the main project directory and execute:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory .\frontend
```

Open your browser:

`http://127.0.0.1:5500`

**Note:** Ensure the required trained model files and other runtime assets are available locally before starting the application.

## 📊 Project Highlights

| Component  | Functionality                                            |
| ---------- | -------------------------------------------------------- |
| CatBoost   | Predicts potential heart stroke risk                     |
| SHAP       | Explains feature importance and prediction contributions |
| LIME       | Provides individual prediction explanations              |
| FastAPI    | Handles backend prediction requests                      |
| HTML & CSS | Provides the user interface                              |

## 🔮 Future Enhancements

- Integration of additional machine learning algorithms for model comparison.
- Enhanced interactive health analytics dashboard.
- Improved prediction visualization and explanation reports.
- Additional explainability and model evaluation techniques.
- Cloud-based deployment and scalability improvements.

## ⚠️ Disclaimer

This application is developed for educational and research purposes. Its predictions are based on machine learning models and should not be considered a medical diagnosis or a substitute for professional medical advice.

Always consult a qualified healthcare professional for medical evaluation and treatment decisions.

## 👨‍💻 Author

**Siddardha Eluri**

GitHub: [@siddardha-eluri](https://github.com/siddardha-eluri)

Project Repository: [Heart Stroke Prediction System](https://github.com/siddardha-eluri/heart-stroke-prediction-system)

Live Application: [Try the Project](https://strokeprediction-eta.vercel.app/)

---

\<p align="center">
&#x20; ⭐ If you find this project interesting, consider giving it a star!
&#x20; \<br>\<br>
&#x20; \<b>Built with ❤️ using Machine Learning and Explainable AI\</b>
\</p>
