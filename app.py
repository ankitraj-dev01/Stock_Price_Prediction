import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import ta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Stock Predictor", layout="wide")

st.title("📈 AI Stock Price Predictor")
st.write("Predict next 7 days using LSTM + Technical Indicators")

symbol = st.text_input("Enter NSE Stock Symbol (Example: RELIANCE.NS)", "RELIANCE.NS")

if st.button("Predict"):

    with st.spinner("Fetching stock data..."):
        data = yf.download(symbol, start="2018-01-01")

    if len(data) < 200:
        st.error("Not enough historical data available.")
    else:
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['EMA_20'] = data['Close'].ewm(span=20).mean()
        data['RSI'] = ta.momentum.RSIIndicator(data['Close']).rsi()
        data.dropna(inplace=True)

        features = data[['Close', 'Volume', 'SMA_20', 'EMA_20', 'RSI']]
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(features)

        X, y = [], []
        for i in range(60, len(scaled)):
            X.append(scaled[i-60:i])
            y.append(scaled[i][0])

        X, y = np.array(X), np.array(y)

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
            LSTM(64),
            Dense(1)
        ])

        model.compile(optimizer='adam', loss='mse')
        model.fit(X, y, epochs=5, batch_size=32, verbose=0)

        last_seq = scaled[-60:]
        predictions = []

        for _ in range(7):
            pred = model.predict(last_seq.reshape(1, 60, 5), verbose=0)[0][0]
            predictions.append(pred)
            new_row = np.array([pred, *last_seq[-1][1:]])
            last_seq = np.vstack((last_seq[1:], new_row))

        predictions = scaler.inverse_transform(
            np.column_stack([predictions, np.zeros((7, 4))])
        )[:, 0]

        st.success("Prediction Complete!")

        fig, ax = plt.subplots()
        ax.plot(range(1, 8), predictions)
        ax.set_title("Next 7 Days Prediction")
        ax.set_xlabel("Day")
        ax.set_ylabel("Predicted Price")
        st.pyplot(fig)

        st.write("### Predicted Prices:")
        st.write(predictions)
