# ✈️ Flight Price Prediction

## 📌 Project Overview

A Machine Learning project that predicts airline ticket prices based on flight-related features such as airline, source and destination cities, number of stops, journey duration, departure and arrival information, and other numerical features.

The project covers the complete Machine Learning workflow — from exploratory data analysis and preprocessing to model training, evaluation, and deployment using Streamlit.

---

## 🎯 Project Objective

The main objective of this project is to build a regression model capable of estimating flight ticket prices from historical flight data.

This project was developed as a practical application of Machine Learning concepts, including:

- Exploratory Data Analysis (EDA)
- Data Cleaning
- Feature Engineering
- Categorical Encoding
- Feature Scaling
- Train/Test Split
- Regression Modeling
- Model Evaluation
- Model Deployment

---

## 📊 Dataset

The project uses airline flight data containing information about flights and their prices.

Important features include:

- Airline
- Source City
- Destination City
- Departure Time
- Arrival Time
- Stops
- Class
- Duration
- Days Left
- Price

The target variable is:

**`price`** — the predicted flight ticket price.

---

## 🔎 Exploratory Data Analysis

Several EDA techniques were performed to understand the dataset and identify relationships between features and ticket prices.

The analysis includes:

- Dataset structure and information
- Missing-value analysis
- Duplicate-value analysis
- Statistical description
- Numerical feature distributions
- Boxplots for detecting extreme values
- Correlation analysis
- Airline price comparison
- Price distribution by number of stops
- Flight distribution by airline
- Departure and arrival time analysis

---

## 🧹 Data Preprocessing

The preprocessing pipeline includes:

1. Removing unnecessary columns.
2. Checking missing values and duplicates.
3. Handling extreme values using percentile clipping.
4. Encoding categorical variables using `LabelEncoder`.
5. Splitting the dataset into training and testing sets.
6. Applying feature scaling to selected numerical features.

The dataset was divided into:

- **80% Training Data**
- **20% Testing Data**

with `random_state=42`.

---

## 🤖 Machine Learning Models

Different regression approaches were explored during the project, including:

### XGBoost Regressor

An XGBoost regression model was trained using:

- `n_estimators = 200`
- `random_state = 42`

### Gradient Boosting Regressor

The final deployed model is a Gradient Boosting Regressor using:

- `n_estimators = 100`
- `random_state = 42`

The model was evaluated using:

- **R² Score**
- **RMSE (Root Mean Squared Error)**

---

## 🚀 Deployment

The trained Gradient Boosting model is integrated into a Streamlit web application.

The application allows users to enter flight information and receive an estimated ticket price.

The deployed application uses the trained `gbr_reg.pkl` model and accepts 11 input features before generating the prediction.

---

## 🖥️ Application

The Streamlit application provides an interactive interface for entering:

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

After entering the information, the application generates the predicted ticket price.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit

---

## 📂 Project Structure

```text
flight-price-prediction/
│
├── airline.ipynb
├── app.py
├── gbr_reg.pkl
├── airlines_flights_data.csv
├── requirements.txt
├── images/
└── README.md
```

---

## ▶️ How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/flight-price-prediction.git
cd flight-price-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

The required Python packages are listed in `requirements.txt`, including Streamlit, NumPy, Scikit-learn, and Joblib.

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 📈 Model Evaluation

The models were evaluated on unseen test data using R² Score and RMSE.

> Model performance values should be taken directly from the final notebook execution.

| Model | R² Score | RMSE |
|---|---:|---:|
| XGBoost | — | — |
| Gradient Boosting | — | — |

---

## 💡 Future Improvements

Possible improvements for future versions include:

- Using One-Hot Encoding instead of Label Encoding for nominal categorical features.
- Building a complete preprocessing pipeline with `Pipeline` and `ColumnTransformer`.
- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Adding MAE and MAPE as additional evaluation metrics.
- Improving the Streamlit interface with dropdown menus instead of numerical codes.
- Adding visualizations to the deployed application.
- Deploying the application online.
- Improving model interpretability using feature importance or SHAP.

---

## 👨‍💻 Author

**Your Name**

Machine Learning Enthusiast | Python | Data Analysis | Machine Learning

---

⭐ If you found this project useful, feel free to star the repository!