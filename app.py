import yfinance as yf
import pandas as pd
import streamlit as st

st.title("Stock Price & RSI Viewer")

stock_symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)")

if not stock_symbol:
    st.stop()

if not stock_symbol.endswith(".NS"):
    stock_symbol += ".NS"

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

if len(data) < 20:
    st.error("Not enough data to calculate RSI.")
    st.stop()

# Manual RSI Calculation
delta = data['Close'].diff()

gain = delta.clip(lower=0)
loss = -1 * delta.clip(upper=0)

avg_gain = gain.rolling(window=14).mean()
avg_loss = loss.rolling(window=14).mean()

rs = avg_gain / avg_loss
data['RSI'] = 100 - (100 / (1 + rs))

# 🔥 DISPLAY SECTION (THIS WAS MISSING)

st.subheader("Closing Price")
st.line_chart(data['Close'])

st.subheader("RSI Indicator")
st.line_chart(data['RSI'])

st.write(data.tail())
