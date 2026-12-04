
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objs as go
import warnings

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)

st.title("📈 Sales Forecasting with Your Uploaded Data")
st.sidebar.header("Model Configuration")

if XGBOOST_AVAILABLE:
    model_type = st.sidebar.selectbox("Choose ML Algorithm:", options=["Random Forest", "XGBoost"], index=0)
else:
    st.sidebar.warning("XGBoost not installed. Using Random Forest only.")
    model_type = "Random Forest"

lag_value = st.sidebar.slider("Select Lag Value (Number of Previous Days):", min_value=1, max_value=30, value=5, step=1)
rolling_window = st.sidebar.slider("Rolling Window Size (days):", min_value=3, max_value=30, value=3, step=1)
split_ratio = st.sidebar.slider("Train-Test Split (% for Training):", min_value=50, max_value=90, value=70, step=5)

uploaded_file = st.file_uploader("Upload a CSV file with 'Order Date' and 'Sales'", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file, encoding='ISO-8859-1')
    st.info("Data source: User uploaded")
else:
    data = pd.read_csv("default_sales.csv", encoding='ISO-8859-1')
    st.info("Data source: Default dataset")

data['Order Date'] = pd.to_datetime(data['Order Date'], errors='coerce', dayfirst=True)
data = data.dropna(subset=['Order Date'])

daily_sales = data.groupby('Order Date', as_index=False)['Sales'].sum()
daily_sales = daily_sales.sort_values('Order Date')

st.subheader("📊 Raw Sales Data")
st.dataframe(daily_sales.head(10))

st.subheader("📉 Raw Sales Data Visualization")
fig_raw = go.Figure()
fig_raw.add_trace(go.Scatter(
    x=daily_sales['Order Date'],
    y=daily_sales['Sales'],
    mode='lines',
    name='Raw Sales',
    line=dict(color='dodgerblue')
))
fig_raw.update_layout(title="Raw Sales Data Over Time", xaxis_title="Order Date", yaxis_title="Sales", autosize=True)
st.plotly_chart(fig_raw, width="stretch")

st.subheader("📋 Summary Statistics")
summary_stats = daily_sales['Sales'].describe().rename('Value').reset_index().rename(columns={'index': 'Statistic'})
summary_stats['Value'] = pd.to_numeric(summary_stats['Value'], errors='coerce')
st.table(summary_stats)

daily_sales[f'rolling_mean_{rolling_window}'] = daily_sales['Sales'].rolling(window=rolling_window).mean()
daily_sales[f'rolling_std_{rolling_window}'] = daily_sales['Sales'].rolling(window=rolling_window).std()
daily_sales = daily_sales.fillna(0)

for i in range(1, lag_value + 1):
    daily_sales[f'lag_{i}'] = daily_sales['Sales'].shift(i)
daily_sales = daily_sales.dropna()

if len(daily_sales) < 10:
    st.error(f"Not enough data after creating features. Try reducing the lag value or uploading more data.")
    st.stop()

feature_cols = [f'lag_{i}' for i in range(1, lag_value + 1)] + [f'rolling_mean_{rolling_window}', f'rolling_std_{rolling_window}']
X = daily_sales[feature_cols]
y = daily_sales['Sales']

split_idx = int(len(daily_sales) * (split_ratio / 100))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

st.subheader(f"🤖 Training {model_type} Model")
with st.spinner(f"Training {model_type} model..."):
    if model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    else:
        model = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

perf_table = pd.DataFrame({
    'Metric': ['RMSE', 'MAE', 'R²', 'Test Data Points'],
    'Value': [rmse, mae, r2, len(y_test)]
})

perf_table['Value'] = pd.to_numeric(perf_table['Value'])
st.subheader("📊 Model Performance")
st.table(perf_table)

daily_sales.loc[X_test.index, 'Predicted Sales'] = y_pred

st.subheader("🔮 Actual vs Predicted Sales (Test Set)")
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=daily_sales.loc[X_test.index, 'Order Date'],
    y=y_test,
    mode='lines',
    name='Actual Sales',
    line=dict(color='royalblue', width=2)
))
fig.add_trace(go.Scatter(
    x=daily_sales.loc[X_test.index, 'Order Date'],
    y=y_pred,
    mode='lines',
    name='Predicted Sales',
    line=dict(color='limegreen', width=2)
))
fig.update_layout(
    title=f"Actual vs Predicted Sales - {model_type} (Lag={lag_value}, Roll={rolling_window})",
    xaxis_title="Order Date",
    yaxis_title="Sales",
    autosize=True,
    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
)
st.plotly_chart(fig, width="stretch")

if hasattr(model, 'feature_importances_'):
    st.subheader("🎯 Feature Importance")
    importance_df = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    fig_importance = go.Figure(go.Bar(
        x=importance_df['Importance'],
        y=importance_df['Feature'],
        orientation='h',
        marker_color='lightcoral'
    ))
    fig_importance.update_layout(title="Feature Importance", xaxis_title="Importance", yaxis_title="Features", autosize=True)
    st.plotly_chart(fig_importance, width="stretch")

st.subheader("💾 Download Results")
if st.button("Generate Download Data"):
    download_data = daily_sales.loc[X_test.index, ['Order Date', 'Sales', 'Predicted Sales']].copy()
    download_data['Error'] = download_data['Sales'] - download_data['Predicted Sales']
    download_data['Absolute Error'] = abs(download_data['Error'])
    csv = download_data.to_csv(index=False)
    st.download_button(
        label="Download Predictions as CSV",
        data=csv,
        file_name=f"sales_predictions_{model_type.lower().replace(' ', '_')}_lag{lag_value}_roll{rolling_window}.csv",
        mime="text/csv"
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### Instructions:")
st.sidebar.markdown("1. Upload CSV with 'Order Date' and 'Sales' columns")
st.sidebar.markdown("2. Adjust lag value, rolling window, and model type")
st.sidebar.markdown("3. View results and download predictions")
