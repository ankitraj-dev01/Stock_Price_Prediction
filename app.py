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
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Price Predictor", layout="centered")

st.title("📈 Stock Price Prediction App")

# Available stocks
stocks = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Tesla": "TSLA",
    "Amazon": "AMZN"
}

# Select stock
selected_stock_name = st.selectbox("Select a Stock", list(stocks.keys()))
selected_stock = stocks[selected_stock_name]

# Predict Button
if st.button("Predict Price"):

    # Download stock data
    data = yf.download(selected_stock, period="6mo")

    if data.empty:
        st.error("No data found for this stock.")
    else:
        data = data[['Close']]
        data = data.dropna()

        # Prepare data for Linear Regression
        data['Day'] = np.arange(len(data))
        X = data[['Day']]
        y = data['Close']

        model = LinearRegression()
        model.fit(X, y)

        # Predict next day
        next_day = np.array([[len(data)]])
        predicted_price = model.predict(next_day)[0]

        # Show predicted price (ONLY ONCE)
        st.subheader("Predicted Next Closing Price:")
        st.success(f"${predicted_price:.2f}")

        # Plot ONLY selected stock
        st.subheader(f"{selected_stock_name} Closing Price Chart")

        plt.figure()
        plt.plot(data['Close'])
        plt.xlabel("Days")
        plt.ylabel("Closing Price")
        st.pyplot(plt)

