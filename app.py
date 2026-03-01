import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Page config
st.set_page_config(page_title="Restaurant Sales Predictor", layout="wide")

# Load Data and Model
@st.cache_data
def load_data():
    df = pd.read_csv('processed_sales.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    return df

daily_sales = load_data()
model = joblib.load('sales_model.pkl')

# --- UI Layout ---
st.title("📊 Restaurant Sales Prediction Dashboard")
st.write("Predict future sales based on historical data.")

# Sidebar - User Input for Prediction
st.sidebar.header("Predict Future Sales")
predict_date = st.sidebar.date_input("Select Date for Prediction", datetime.now())

# Perform Prediction
input_features = [[predict_date.year, predict_date.month, predict_date.day, predict_date.weekday()]]
prediction = model.predict(input_features)[0]

# Display Prediction
st.sidebar.success(f"Predicted Sales for {predict_date}: **${prediction:,.2f}**")

# --- Visualizations ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Historical Daily Sales")
    fig, ax = plt.subplots()
    sns.lineplot(data=daily_sales, x='Order Date', y='Order Total', ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

with col2:
    st.subheader("Sales Distribution by Day of Week")
    fig2, ax2 = plt.subplots()
    sns.boxplot(data=daily_sales, x='DayOfWeek', y='Order Total', ax=ax2)
    ax2.set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    st.pyplot(fig2)

# Show Data
if st.checkbox("Show Raw Data"):
    st.dataframe(daily_sales)
