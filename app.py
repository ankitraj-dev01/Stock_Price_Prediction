import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib

st.set_page_config(page_title="Stock Price Prediction", layout="wide")

st.title("📈 Stock Price Prediction App")

stock_symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)")
predict_button = st.button("Predict")

if predict_button:

    if not stock_symbol:
        st.error("Please enter stock symbol")
        st.stop()

    if not stock_symbol.endswith(".NS"):
        stock_symbol += ".NS"

    # Load model & scaler
    model = load_model("model.h5", compile=False)
    scaler = joblib.load("scaler.save")

    # Download stock data
    data = yf.download(stock_symbol, period="6mo", auto_adjust=True)
    close = data["Close"].dropna().to_frame()

    if data.empty:
        st.error("Invalid stock symbol")
        st.stop()

    if "Close" not in data.columns:
        st.error("Close column missing")
        st.stop()

    close = data[["Close"]].dropna()

    if len(close) < 60:
        st.error("Not enough data for prediction")
        st.stop()

    # Show last 60 closing prices
    st.subheader("Last 60 Days Closing Price")
    st.line_chart(close.tail(60))

    # Scale data
    scaled = scaler.transform(close)

    last_60 = scaled[-60:]
    X = last_60.reshape(1, 60, 1)

    prediction = model.predict(X)
    predicted_price = scaler.inverse_transform(prediction)[0][0]

    st.subheader("Predicted Next Day Price")
    st.success(f"₹ {round(predicted_price, 2)}")
