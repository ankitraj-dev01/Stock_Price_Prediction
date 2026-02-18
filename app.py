import yfinance as yf
import pandas as pd
import streamlit as st
import numpy as np

st.title("Stock Price & RSI Predictor")

stock_symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)")

predict_button = st.button("Predict")

if predict_button:

    if not stock_symbol:
        st.error("Please enter stock symbol")
        st.stop()

    if not stock_symbol.endswith(".NS"):
        stock_symbol += ".NS"

    # Fetch data
    data = yf.download(stock_symbol, period="1y", progress=False)

    if data is None or data.empty:
        st.error("Invalid stock symbol or no data found.")
        st.stop()

    data = data.dropna()

    if len(data) < 20:
        st.error("Not enough data.")
        st.stop()

    # RSI Calculation
    delta = data['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / avg_loss
    data['RSI'] = 100 - (100 / (1 + rs))

    # Simple Prediction (Next Day = Last Price + Average Change)
    data['Change'] = data['Close'].diff()
    avg_change = data['Change'].mean()

    last_price = data['Close'].iloc[-1]
    predicted_price = last_price + avg_change

    # Display
    st.subheader("Closing Price")
    st.line_chart(data['Close'])

    st.subheader("RSI Indicator")
    st.line_chart(data['RSI'])

    st.subheader("Prediction")
    st.success(f"Predicted Next Price: ₹ {predicted_price:.2f}")
