# 📈 Stock Price Predictor & Portfolio Tracker

A machine learning + deep learning project that predicts stock prices using **LSTM (Long Short-Term Memory)** neural networks and includes a simple **Portfolio Tracker**.

---

## 🚀 Features

| Feature | Details |
|---|---|
| 📊 EDA | Closing price, moving averages, candlestick chart, volume, daily return distribution |
| 🤖 LSTM Prediction | Keras LSTM model trained on historical prices |
| 🎯 Evaluation | RMSE, MAE, Actual vs Predicted chart |
| 🔮 Future Forecast | Predicts next N days of stock price |
| 💼 Portfolio Tracker | Add stocks, track gain/loss, pie chart breakdown |

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow / Keras** – LSTM model
- **Scikit-learn** – MinMaxScaler, train-test split, metrics
- **yfinance** – Free stock data (no API key needed)
- **Streamlit** – Interactive web UI
- **Plotly** – Interactive charts
- **Pandas / NumPy** – Data processing

---

## 📁 Project Structure

```
├── app.py            # Main Streamlit UI
├── data_loader.py    # Data fetching, EDA, preprocessing
├── model.py          # LSTM model (build, train, evaluate, predict)
└── requirements.txt  # Dependencies
```

---

## ⚙️ How to Run

1. **Clone or Download this repo**
   ```bash
   git clone https://github.com/Sanidhyaasati/stock-price-predictor
   cd stock-price-predictor
   ```
   > Or click **Code → Download ZIP** on GitHub and extract it

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**
   ```bash
   python -m streamlit run app.py
   ```

4. **Open browser** → `http://localhost:8501`

---

## 📸 Screenshots

### 🖥️ App Overview – Key Statistics
![App Overview](ss/Screenshot%202026-07-03%20171725.png)

### 📉 Closing Price with Moving Averages
![Moving Averages](ss/newplot.png)

### 🕯️ Candlestick Chart
![Candlestick](ss/newplot%20(1).png)

### 📊 Daily Return Distribution
![Daily Returns](ss/newplot%20(2).png)

### 📦 Trading Volume
![Volume](ss/newplot%20(3).png)

---

## 📌 How to Use

1. Enter a stock ticker (e.g., `AAPL`, `TSLA`, `GOOGL`)
2. Select date range
3. Adjust LSTM settings (lookback days, epochs)
4. Click **🚀 Fetch & Train**
5. Explore EDA → Prediction → Portfolio tabs

---

## 🧠 Model Architecture

```
Input → LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(1)
```

- **Optimizer**: Adam
- **Loss**: Mean Squared Error
- **Train/Val Split**: 80/20 (time-ordered)

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Stock predictions are not financial advice.
