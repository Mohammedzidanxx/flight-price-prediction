# ✈️ Flight Price Prediction

## 📌 Project Overview

A Machine Learning project for predicting airline ticket prices using historical flight data.

The project covers the complete Machine Learning workflow, including data exploration, preprocessing, feature engineering, model training, model evaluation, and deployment using Streamlit.

---

## 🎯 Project Objective

The main objective of this project is to build regression models capable of predicting flight ticket prices based on different flight-related features.

The project focuses on comparing multiple Machine Learning models and selecting an appropriate model for practical prediction.

---

## 📊 Dataset

The project uses airline flight data containing information about flights and their prices.

The features used in the prediction process include:

- Airline
- Source
- Destination
- Number of Stops
- Day
- Month
- Flight Duration
- Departure Hour
- Arrival Hour
- Price per Kilometer
- Distance

The target variable is:

**`Price` — the flight ticket price.**

---

## 🔎 Exploratory Data Analysis

The dataset was explored to understand the structure of the data and identify important patterns and relationships.

The analysis included:

- Dataset information
- Statistical analysis
- Missing-value analysis
- Duplicate-value analysis
- Feature distributions
- Outlier analysis
- Correlation analysis
- Relationship between flight features and ticket prices

---

## 🧹 Data Preprocessing

Several preprocessing and feature engineering steps were performed before training the models.

These steps included:

- Data cleaning
- Handling categorical features
- Encoding categorical variables
- Feature engineering
- Selecting relevant features
- Splitting the dataset into training and testing sets
- Feature scaling where required

The data was divided into:

- **80% Training Data**
- **20% Testing Data**

using `random_state=42`.

---

## 🤖 Machine Learning Models

Multiple regression models were trained and evaluated during the project.

### 1. XGBoost Regressor

XGBoost was trained with:

- `n_estimators = 200`
- `random_state = 42`

### 2. Gradient Boosting Regressor

Gradient Boosting was trained with:

- `n_estimators = 100`
- `random_state = 42`

---

## 📈 Model Evaluation

The models were evaluated using:

- **R² Score**
- **RMSE (Root Mean Squared Error)**

### Results

| Model | R² Score | RMSE |
|---|---:|---:|
| **XGBoost Regressor** | **0.986** | **2674.54** |
| Gradient Boosting Regressor | 0.957 | 4734.58 |

### 🏆 Best Performing Model

Based on the evaluation results, **XGBoost Regressor achieved the best performance** among the evaluated models.

It achieved:

- **R² Score: 0.986**
- **RMSE: 2674.54**

---

## 🚀 Deployment

A Streamlit web application was created to provide an interactive interface for predicting flight ticket prices.

The current application loads the trained **Gradient Boosting Regressor** model from:

```text
gbr_reg.pkl
```

Users can enter flight information and receive an estimated ticket price.

The application accepts the following inputs:

- Airline
- Source
- Destination
- Number of Stops
- Day
- Month
- Flight Duration
- Departure Hour
- Arrival Hour
- Price per Kilometer
- Distance

The application then passes these features to the trained model and displays the predicted ticket price.

---

## 🖥️ Streamlit Application

The application provides a simple interface where users enter their flight information and click **"Predict Price"** to generate the estimated ticket price.

The deployed application uses the saved Gradient Boosting model and returns the prediction in Egyptian Pounds.

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **XGBoost**
- **Joblib**
- **Streamlit**

---

## 📂 Project Structure

```text
flight-price-prediction/
│
├── README.md
├── airline.ipynb
├── app.py
├── airlines_flights_data.csv
├── gbr_reg.pkl
└── requirements.txt
```

---

## ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/flight-price-prediction.git
cd flight-price-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 💡 Future Improvements

Some possible improvements for future versions include:

- Deploying the application online.
- Replacing numerical category codes with user-friendly dropdown menus.
- Improving the preprocessing pipeline.
- Using `Pipeline` and `ColumnTransformer`.
- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Adding additional evaluation metrics such as MAE and MAPE.
- Improving model interpretability using feature importance or SHAP.
- Integrating the best-performing model into the deployed application.
- Improving the Streamlit UI and adding interactive visualizations.

---

## 👨‍💻 Author

**Your Name**

Machine Learning Enthusiast | Python | Data Analysis | Machine Learning

---

⭐ If you found this project useful, feel free to star the repository!