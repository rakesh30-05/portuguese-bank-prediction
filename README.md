# 🏦 Portuguese Bank Marketing Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-brightgreen)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-orange)
![Status](https://img.shields.io/badge/Status-Live-success)

## 📌 Project Overview
This project predicts whether a bank client will subscribe to a **term deposit** based on demographic, financial, and campaign interaction data from a Portuguese banking institution.

The dataset contains **41,188 records** with **20 features** collected from direct marketing phone campaigns.

---

## 🎯 Problem Statement
The bank marketing team conducts phone campaigns to promote term deposit subscriptions. The goal is to build a machine learning model that can predict which clients are most likely to subscribe — enabling the team to focus their efforts on high-potential customers and improve campaign efficiency.

---

## 📂 Dataset
- **Source:** UCI Machine Learning Repository — Bank Marketing Dataset
- **File:** bank-additional-full.csv
- **Rows:** 41,188
- **Features:** 20 input features + 1 target variable (y)
- **Target:** y — Has the client subscribed to a term deposit? (yes/no)

---

## 🔧 Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core programming language |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | Preprocessing & ML models |
| Imbalanced-learn | SMOTE for class imbalance |
| LightGBM | Best performing model |
| XGBoost | Gradient boosting model |
| Matplotlib & Seaborn | Data visualization |
| Streamlit | Web application deployment |
| Joblib | Model saving & loading |

---

## ⚙️ ML Pipeline
Data Loading → EDA → Preprocessing → Feature Engineering

→ Train-Test Split → Scaling → SMOTE → Model Training

→ Hyperparameter Tuning → Evaluation → Deployment

---

## 🤖 Models Trained
| Model | ROC-AUC (Before) | ROC-AUC (After Tuning) |
|-------|-----------------|----------------------|
| LightGBM | 0.9474 | **0.9478 ✅** |
| XGBoost | 0.9453 | 0.9439 |
| Random Forest | 0.9390 | 0.9436 |
| Logistic Regression | 0.9326 | 0.9325 |
| SVM | 0.9110 | — |

---

## 🏆 Best Model — LightGBM

| Metric | Score |
|--------|-------|
| Accuracy | 0.9128 |
| Precision | 0.6365 |
| Recall | 0.6076 |
| F1 Score | 0.6217 |
| ROC-AUC | **0.9478** |

---

## 🚀 Live Demo
🔗 **[Click here to open the app](https://rakesh30-05-portuguese-bank-prediction.streamlit.app)**

---

## 📸 App Features
- ✅ Single client prediction with all input fields
- ✅ Batch prediction via CSV file upload
- ✅ Subscription probability score
- ✅ Downloadable prediction results
- ✅ Green & White professional theme

---

## 📁 Project Structure
portuguese-bank-prediction/

├── app.py                        # Streamlit web application

├── Portuguese_Bank.ipynb         # Jupyter Notebook (full pipeline)

├── portuguese_bank_model.pkl     # Saved LightGBM model

├── scaler.pkl                    # Saved StandardScaler

├── requirements.txt              # Python dependencies

└── README.md                     # Project documentation

---

## ▶️ Run Locally
```bash
# Clone the repository
git clone https://github.com/rakesh30-05/portuguese-bank-prediction.git

# Navigate to folder
cd portuguese-bank-prediction

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

---

## 📊 Key Insights
- **Call duration** is the most important feature — longer calls lead to more subscriptions
- **Retired and student** customers show higher subscription rates
- **March, September, and October** are the best months to run campaigns
- Customers with **no existing loans** are more likely to subscribe
- **Previous campaign success** strongly predicts future subscription

---

## 👨‍💻 Author
**D N Rakesh**
- 🔗 [LinkedIn](https://www.linkedin.com/in/your-linkedin)
- 🐙 [GitHub](https://github.com/rakesh30-05)

---

## ⭐ If you found this project helpful, please give it a star!

Steps to add README:

Open Notepad
