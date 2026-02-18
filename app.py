import yfinance as yf
import pandas as pd
import ta
import streamlit as st

# Fetch stock data
data = yf.download(stock_symbol, period="1y", progress=False)

# Safety checks
if data is None or data.empty:
    st.error("❌ Invalid stock symbol or no data found.")
    st.stop()

if 'Close' not in data.columns:
    st.error("❌ Close column missing in stock data.")
    st.stop()

data = data.dropna()

# RSI Calculation
try:
    rsi_indicator = ta.momentum.RSIIndicator(close=data['Close'])
    data['RSI'] = rsi_indicator.rsi()
except Exception as e:
    st.error("❌ Error calculating RSI.")
    st.stop()
