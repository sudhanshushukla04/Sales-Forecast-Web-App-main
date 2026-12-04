# 📊 Sales Forecast Web App

An interactive **sales forecasting web application** built with **Python, Streamlit, Scikit-learn, XGBoost, and Plotly**. The application allows users to explore historical sales data, configure forecasting models, visualize predictions, and download forecast results.

## 🚀 Features

* Upload your own sales CSV or use the built-in sample dataset
* Choose between **Random Forest** and **XGBoost** models
* Configure **lag features** and **rolling-window features**
* Aggregate sales data at the daily level
* Visualize historical sales trends
* Evaluate model performance
* Display feature importance
* Interactive Plotly visualizations
* Download forecast results as CSV

## 🛠️ Tech Stack

* **Python**
* **Streamlit**
* **Pandas**
* **Scikit-learn**
* **XGBoost**
* **Plotly**

## 📁 Project Structure

```text
Sales-Forecast-Web-App/
│
├── app.py
├── default_sales.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/satya28-hub/Sales-Forecast-Web-App.git
cd Sales-Forecast-Web-App
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Data Format

Your CSV file should contain at least the following columns:

| Column       | Type    | Description              |
| ------------ | ------- | ------------------------ |
| `Order Date` | Date    | Date of the sales record |
| `Sales`      | Numeric | Sales value for the date |

## 🔍 How It Works

1. Load the built-in dataset or upload a custom sales CSV.
2. Process and aggregate sales data by day.
3. Create time-series features using configurable lag and rolling-window values.
4. Select a forecasting model:

   * Random Forest
   * XGBoost
5. Generate sales forecasts.
6. Evaluate model performance and visualize results.
7. Download the forecast results for further analysis.

## 📈 Visualizations

The application provides interactive visualizations for:

* Historical sales trends
* Forecasted sales
* Model performance
* Feature importance

## 🎯 Project Highlights

* Built an interactive machine-learning forecasting application using **Streamlit**.
* Implemented **time-series feature engineering** using lag and rolling-window features.
* Integrated **Random Forest and XGBoost** for sales prediction.
* Added interactive visual analytics using **Plotly**.
* Enabled users to configure forecasting parameters and download prediction results.

## 👨‍💻 Author

**Satyabytes**

GitHub: https://github.com/satya28-hub
