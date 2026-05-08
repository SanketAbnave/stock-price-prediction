import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import pickle

from tensorflow.keras.models import load_model # type: ignore

# -----------------------------
# Load Model and Scaler
# -----------------------------

model = load_model("stock_lstm_model.h5")

scaler = pickle.load(open("scaler.pkl", "rb"))

# -----------------------------
# App Title
# -----------------------------

st.title("📈 Stock Price Prediction Using LSTM")

st.write("Predict future stock prices using Deep Learning")

# -----------------------------
# User Input
# -----------------------------

stock_symbol = st.text_input(
    "Enter Stock Symbol",
    "AAPL"
)

# -----------------------------
# Download Stock Data
# -----------------------------

data = yf.download(
    stock_symbol,
    start="2015-01-01",
    end="2024-01-01"
)

# -----------------------------
# Show Dataset
# -----------------------------

st.subheader("Stock Dataset")

st.write(data.tail())

# -----------------------------
# Plot Closing Price
# -----------------------------

st.subheader("Closing Price Chart")

st.line_chart(data['Close'])

# -----------------------------
# Prepare Data
# -----------------------------

dataset = data['Close'].values

dataset = dataset.reshape(-1,1)

scaled_data = scaler.fit_transform(dataset)

# -----------------------------
# Get Last 60 Days
# -----------------------------

last_60_days = scaled_data[-60:]

X_test = []

X_test.append(last_60_days[:,0])

X_test = np.array(X_test)

X_test = np.reshape(
    X_test,
    (X_test.shape[0],
     X_test.shape[1],
     1)
)

# -----------------------------
# Prediction
# -----------------------------

prediction = model.predict(X_test)

prediction = scaler.inverse_transform(prediction)

# -----------------------------
# Display Prediction
# -----------------------------

st.subheader("Predicted Next Day Price")

st.success(f"${prediction[0][0]:.2f}")