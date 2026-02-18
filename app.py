from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib
#Changes
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from pandas.tseries.offsets import BDay
#Changes

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model("model.h5", compile=False)
scaler = joblib.load("scaler.save")

class StockRequest(BaseModel):
    symbol: str

@app.get("/")
def home():
    return {"message": "Stock Prediction API is running"}

@app.post("/predict")
def predict(req: StockRequest):
    data = yf.download(req.symbol, period="3mo")

    # VERY IMPORTANT: use Close prices
    close = data[['Close']]

    # scale
    scaled = scaler.transform(close)

    # take last 60 days
    last_60 = scaled[-60:]
    X = last_60.reshape(1, 60, 1)

    # prediction
    pred = model.predict(X)
    price = scaler.inverse_transform(pred)[0][0]

    return {
        "predicted_price": float(price),
        "last_prices": close.tail(60).values.flatten().tolist()
    }
