import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

st.title("Stock Price Prediction")

# --- Fetch Data ---
ticker = st.text_input("Enter Stock Ticker", "AAPL")
data = yf.download(ticker, period="6mo")
st.write("### Historical Prices", data.tail())

# --- Plot Historical Closing Prices ---
st.line_chart(data['Close'])

# --- Simple Prediction Model ---
# Using last 5 days to predict next 5 days
data['Day'] = np.arange(len(data))
X = data['Day'].values.reshape(-1, 1)
y = data['Close'].values

model = LinearRegression()
model.fit(X, y)

# Predict next 5 days
future_days = np.arange(len(data), len(data) + 5).reshape(-1, 1)
predicted_prices = model.predict(future_days)

# Flatten array to avoid numpy formatting errors
predicted_prices = predicted_prices.flatten()

st.write("### Predicted Prices for Next 5 Days")
for i, price in enumerate(predicted_prices, start=1):
    st.write(f"Day +{i}: ${price:.2f}")
