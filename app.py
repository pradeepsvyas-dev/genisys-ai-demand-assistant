import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta

st.set_page_config(page_title="Genisys AI Demand Assistant", layout="wide")

# =============================
# Synthetic Data Generator
# =============================
@st.cache_data
def generate_data():
    np.random.seed(42)
    days = 365
    stores = 3
    skus = 50

    records = []

    for store in range(1, stores+1):
        for sku in range(1, skus+1):
            base_demand = np.random.randint(20, 80)
            for day in range(days):
                date = datetime.today() - timedelta(days=days-day)
                seasonality = 10*np.sin(2*np.pi*day/7)
                promo = np.random.choice([0, 1], p=[0.9, 0.1]) * np.random.randint(10, 30)
                noise = np.random.normal(0, 5)
                demand = max(0, base_demand + seasonality + promo + noise)
                records.append([date, store, sku, int(demand)])

    df = pd.DataFrame(records, columns=["date", "store", "sku", "sales"])
    return df

data = generate_data()

# =============================
# Forecast Function
# =============================
def forecast_sku(store, sku, days=7):
    df = data[(data.store == store) & (data.sku == sku)].copy()
    df["day"] = np.arange(len(df))
    
    X = df[["day"]]
    y = df["sales"]
    
    model = LinearRegression()
    model.fit(X, y)

    future_days = np.arange(len(df), len(df)+days).reshape(-1,1)
    predictions = model.predict(future_days)
    
    return df, predictions

# =============================
# UI Styling (Futuristic)
# =============================
st.markdown("""
<style>
body {background-color: #0E1117; color: white;}
.stTextInput>div>div>input {background-color: #1E222A; color: white;}
</style>
""", unsafe_allow_html=True)

st.title("🤖 Genisys AI Demand Assistant")
st.subheader("AI-Powered Store + SKU Demand Forecasting")

# =============================
# Sidebar
# =============================
store = st.sidebar.selectbox("Select Store", [1,2,3])
sku = st.sidebar.selectbox("Select SKU", list(range(1,51)))

# =============================
# Forecast Section
# =============================
df, predictions = forecast_sku(store, sku)

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df["date"],
    y=df["sales"],
    mode='lines',
    name='Historical Sales'
))

future_dates = [df["date"].iloc[-1] + timedelta(days=i+1) for i in range(7)]

fig.add_trace(go.Scatter(
    x=future_dates,
    y=predictions,
    mode='lines',
    name='Forecast',
    line=dict(dash='dash')
))

fig.update_layout(
    template="plotly_dark",
    title=f"Forecast for Store {store} - SKU {sku}"
)

st.plotly_chart(fig, use_container_width=True)

# =============================
# Inventory Intelligence
# =============================
current_stock = np.random.randint(100, 300)
forecast_total = int(sum(predictions))
lead_time = np.random.randint(3, 7)

reorder_point = int((forecast_total/7)*lead_time + 1.65*np.std(df["sales"])*np.sqrt(lead_time))
stockout_risk = max(0, (forecast_total - current_stock) / forecast_total * 100)

st.markdown("### 📦 Inventory Intelligence")
st.write(f"Current Stock: {current_stock} units")
st.write(f"Forecast Demand (7 days): {forecast_total} units")
st.write(f"Reorder Point: {reorder_point} units")
st.write(f"Stockout Risk: {round(stockout_risk,2)}%")

if current_stock < forecast_total:
    st.error("⚠ High Risk of Stockout — Reorder Recommended")
else:
    st.success("✅ Inventory Level Healthy")

# =============================
# AI Chat Simulation
# =============================
st.markdown("### 💬 AI Chat")

user_query = st.text_input("Ask the AI (e.g., 'Will this SKU stock out?')")

if user_query:
    if "stock" in user_query.lower():
        if current_stock < forecast_total:
            st.write("Yes. Based on forecast, this SKU is likely to stock out within 7 days. Reorder immediately.")
        else:
            st.write("No immediate stockout risk detected.")
    elif "forecast" in user_query.lower():
        st.write(f"Expected demand over next 7 days is {forecast_total} units.")
    else:
        st.write("AI Analysis Complete. Please refine your question.")
