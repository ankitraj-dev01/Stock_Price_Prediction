import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib

st.title("Stock Price Prediction App")

stock_symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)")
predict_button = st.button("Predict")

if predict_button:

    if not stock_symbol:
        st.error("Please enter stock symbol")
        st.stop()

    if not stock_symbol.endswith(".NS"):
        stock_symbol += ".NS"

    # Load model and scaler
    model = load_model("model.h5", compile=False)
    scaler = joblib.load("scaler.save")

    # Download stock data
    data = yf.download(stock_symbol, period="3mo")

    if data.empty:
        st.error("Invalid stock symbol")
        st.stop()

    close = data[['Close']]

    if len(close) < 60:
        st.error("Not enough data for prediction")
        st.stop()

    # Scale data
    scaled = scaler.transform(close)

    # Last 60 days
    last_60 = scaled[-60:]
    X = last_60.reshape(1, 60, 1)

    # Predict
    pred = model.predict(X)
    price = scaler.inverse_transform(pred)[0][0]

    # Show results
    st.subheader("Last 60 Days Closing Price")
    st.line_chart(close.tail(60))

    st.success(f"Predicted Next Day Price: ₹ {price:.2f}")
