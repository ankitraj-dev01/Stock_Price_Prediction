# import streamlit as st
# import yfinance as yf
# import numpy as np
# import pandas as pd
# from tensorflow.keras.models import load_model
# import joblib

# # -------------------- PAGE CONFIG --------------------
# st.set_page_config(page_title="Stock Price Prediction", layout="wide")

# st.title("📈 Stock Price Prediction App")

# # -------------------- INPUT --------------------
# stock_symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)")
# predict_button = st.button("Predict")

# # -------------------- MAIN LOGIC --------------------
# if predict_button:

#     if not stock_symbol:
#         st.error("Please enter stock symbol")
#         st.stop()

#     # Automatically add .NS if missing
#     if not stock_symbol.endswith(".NS"):
#         stock_symbol += ".NS"

#     try:
#         # Load model & scaler
#         model = load_model("model.h5", compile=False)
#         scaler = joblib.load("scaler.save")
#     except Exception as e:
#         st.error("Model or scaler file not found!")
#         st.stop()

#     # Download stock data
#     data = yf.download(stock_symbol, period="6mo", auto_adjust=True)

#     if data.empty:
#         st.error("Invalid stock symbol or no data found.")
#         st.stop()

#     # Fix MultiIndex columns (important for Streamlit Cloud)
#     if isinstance(data.columns, pd.MultiIndex):
#         data.columns = data.columns.get_level_values(0)

#     if "Close" not in data.columns:
#         st.error("Close column not found in stock data.")
#         st.write(data.head())
#         st.stop()

#     close = data["Close"].dropna()

#     if len(close) < 60:
#         st.error("Not enough data for prediction (minimum 60 days required).")
#         st.stop()

#     # -------------------- SHOW GRAPH --------------------
#     st.subheader("Last 60 Days Closing Price")
#     chart_data = close.tail(60).reset_index(drop=True)
#     st.line_chart(chart_data)

#     # -------------------- PREPARE DATA FOR MODEL --------------------
#     scaled_data = scaler.transform(close.values.reshape(-1, 1))

#     last_60 = scaled_data[-60:]
#     X_input = last_60.reshape(1, 60, 1)

#     # -------------------- PREDICTION --------------------
#     prediction = model.predict(X_input)
#     predicted_price = scaler.inverse_transform(prediction)[0][0]

#     # -------------------- OUTPUT --------------------
#     st.subheader("Predicted Next Day Price")
#     st.success(f"₹ {round(predicted_price, 2)}")



import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib

st.set_page_config(page_title="Multi Stock Predictor", layout="wide")
st.title("📈 Multi Stock Price Prediction")

STOCKS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]

selected_stock = st.selectbox("Select Stock", STOCKS)
predict = st.button("Predict Next Day Price")

# ---------------- Load Model ----------------
model = load_model("model.h5", compile=False)
scaler = joblib.load("scaler.save")

# ---------------- Fetch Data (ONCE) ----------------
raw = yf.download(
    tickers=STOCKS,
    period="6mo",
    group_by="ticker",
    auto_adjust=True,
    progress=False
)

if raw.empty:
    st.error("Yahoo Finance not responding.")
    st.stop()

# ---------------- Build Clean Closing DataFrame ----------------
close_df = pd.DataFrame()

for s in STOCKS:
    try:
        series = raw[s]["Close"].dropna().tail(60).reset_index(drop=True)
        close_df[s] = series
    except:
        pass

if close_df.empty:
    st.error("Unable to load stock closing prices.")
    st.stop()

# ---------------- Show Graph ----------------
st.subheader("Last 60 Days Closing Price Comparison")
st.line_chart(close_df)

# ---------------- Prediction ----------------
if predict:

    close = close_df[selected_stock].dropna()

    if len(close) < 60:
        st.error("Not enough data for prediction.")
        st.stop()

    scaled = scaler.transform(close.values.reshape(-1,1))
    X = scaled[-60:].reshape(1,60,1)

    pred = model.predict(X)
    price = scaler.inverse_transform(pred)[0][0]

    st.subheader(f"Predicted Next Day Price – {selected_stock}")
    st.success(f"₹ {round(price,2)}")


    st.subheader(f"Predicted Next Day Price for {selected_stock}")
    st.success(f"₹ {round(price,2)}")

