# ============================================================
# app.py  –  Streamlit UI
# Run with:  streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta

from data_loader import fetch_stock_data, get_eda_stats, add_indicators, prepare_lstm_data
from model import build_lstm_model, train_model, evaluate_model, predict_future

# -----------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------
st.set_page_config(
    page_title="📈 Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Predictor & Portfolio Tracker")
st.markdown("*Powered by LSTM Deep Learning + Scikit-learn*")
st.divider()

# -----------------------------------------------------------
# SIDEBAR – User Inputs
# -----------------------------------------------------------
st.sidebar.header("⚙️ Settings")

ticker  = st.sidebar.text_input("Stock Ticker Symbol", value="AAPL").upper().strip()
start   = st.sidebar.date_input("Start Date", value=date(2020, 1, 1))
end     = st.sidebar.date_input("End Date",   value=date.today())
lookback= st.sidebar.slider("Lookback Days (LSTM window)", 30, 120, 60)
epochs  = st.sidebar.slider("Training Epochs", 5, 50, 10)
future_days = st.sidebar.slider("Days to Predict into Future", 7, 60, 30)

run_btn = st.sidebar.button("🚀 Fetch & Train", use_container_width=True)

# -----------------------------------------------------------
# PORTFOLIO TRACKER  (stored in session state)
# -----------------------------------------------------------
st.sidebar.divider()
st.sidebar.subheader("💼 Portfolio Tracker")

p_ticker = st.sidebar.text_input("Add Stock to Portfolio", value="TSLA")
p_qty    = st.sidebar.number_input("Quantity", min_value=1, value=10)
p_buy    = st.sidebar.number_input("Buy Price ($)", min_value=0.01, value=100.0)

if st.sidebar.button("➕ Add to Portfolio"):
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = []
    st.session_state.portfolio.append({
        "Ticker": p_ticker.upper(),
        "Qty"   : p_qty,
        "Buy ($)": p_buy
    })
    st.sidebar.success(f"Added {p_ticker.upper()}!")

# -----------------------------------------------------------
# TABS
# -----------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 EDA", "🤖 Prediction", "💼 Portfolio"])

# ===========================================================
# TAB 1 – EDA
# ===========================================================
with tab1:
    if run_btn:
        with st.spinner(f"Downloading {ticker} data..."):
            df = fetch_stock_data(ticker, start, end)
            st.session_state["df"]     = df
            st.session_state["ticker"] = ticker

    if "df" in st.session_state:
        df     = st.session_state["df"]
        ticker = st.session_state["ticker"]
        df_ind = add_indicators(df)

        # ── Key Stats ──────────────────────────────────────
        st.subheader(f"📌 {ticker} – Key Statistics")
        stats = get_eda_stats(df)
        cols  = st.columns(4)
        for i, (k, v) in enumerate(stats.items()):
            cols[i % 4].metric(k, v)

        st.divider()

        # ── Closing Price + Moving Averages ────────────────
        st.subheader("📉 Closing Price with Moving Averages")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=df_ind.index, y=df_ind["Close"].squeeze(),
                                   name="Close",  line=dict(color="#00b4d8", width=1.5)))
        fig1.add_trace(go.Scatter(x=df_ind.index, y=df_ind["MA20"].squeeze(),
                                   name="MA20",   line=dict(color="#f77f00", width=1.5, dash="dash")))
        fig1.add_trace(go.Scatter(x=df_ind.index, y=df_ind["MA50"].squeeze(),
                                   name="MA50",   line=dict(color="#d62828", width=1.5, dash="dot")))
        fig1.update_layout(xaxis_title="Date", yaxis_title="Price ($)", height=400,
                            template="plotly_dark")
        st.plotly_chart(fig1, use_container_width=True)

        # ── Candlestick Chart ──────────────────────────────
        st.subheader("🕯️ Candlestick Chart (last 90 days)")
        df90 = df.tail(90)
        fig2 = go.Figure(go.Candlestick(
            x=df90.index,
            open =df90["Open"].squeeze(),
            high =df90["High"].squeeze(),
            low  =df90["Low"].squeeze(),
            close=df90["Close"].squeeze()
        ))
        fig2.update_layout(xaxis_title="Date", yaxis_title="Price ($)", height=400,
                            template="plotly_dark", xaxis_rangeslider_visible=False)
        st.plotly_chart(fig2, use_container_width=True)

        # ── Daily Returns Distribution ─────────────────────
        st.subheader("📊 Daily Return Distribution")
        daily_ret = df_ind["Daily Return"].dropna()
        fig3 = go.Figure(go.Histogram(x=daily_ret, nbinsx=50,
                                       marker_color="#48cae4", opacity=0.8))
        fig3.update_layout(xaxis_title="Daily Return (%)", yaxis_title="Frequency",
                            height=350, template="plotly_dark")
        st.plotly_chart(fig3, use_container_width=True)

        # ── Volume Chart ───────────────────────────────────
        st.subheader("📦 Trading Volume")
        fig4 = go.Figure(go.Bar(x=df.index, y=df["Volume"].squeeze(),
                                 marker_color="#90e0ef", opacity=0.7))
        fig4.update_layout(xaxis_title="Date", yaxis_title="Volume", height=300,
                            template="plotly_dark")
        st.plotly_chart(fig4, use_container_width=True)

        # ── Raw Data Table ─────────────────────────────────
        with st.expander("🗃️ View Raw Data"):
            st.dataframe(df.tail(50), use_container_width=True)
    else:
        st.info("👈 Enter a ticker and click **Fetch & Train** to get started.")

# ===========================================================
# TAB 2 – PREDICTION
# ===========================================================
with tab2:
    if run_btn and "df" in st.session_state:
        df     = st.session_state["df"]
        ticker = st.session_state["ticker"]

        # ── Prepare data ───────────────────────────────────
        with st.spinner("Preparing data..."):
            X, y, scaler = prepare_lstm_data(df, lookback=lookback)

        # ── Build & Train ──────────────────────────────────
        with st.spinner(f"Training LSTM for {epochs} epochs... ⏳"):
            model = build_lstm_model(lookback=lookback)
            model, history, X_val, y_val = train_model(model, X, y, epochs=epochs)

        st.session_state["model"]  = model
        st.session_state["scaler"] = scaler
        st.session_state["df_pred"]= df
        st.success("✅ Model trained successfully!")

        # ── Training Loss Curve ────────────────────────────
        st.subheader("📉 Training Loss Curve")
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(y=history.history["loss"],
                                       name="Train Loss", line=dict(color="#00b4d8")))
        fig_loss.add_trace(go.Scatter(y=history.history["val_loss"],
                                       name="Val Loss", line=dict(color="#f77f00", dash="dash")))
        fig_loss.update_layout(xaxis_title="Epoch", yaxis_title="Loss (MSE)",
                                height=300, template="plotly_dark")
        st.plotly_chart(fig_loss, use_container_width=True)

        # ── Actual vs Predicted ────────────────────────────
        st.subheader("🎯 Actual vs Predicted (Validation Set)")
        actual, preds, rmse, mae = evaluate_model(model, X_val, y_val, scaler)

        col1, col2 = st.columns(2)
        col1.metric("RMSE ($)", rmse, help="Root Mean Squared Error – lower is better")
        col2.metric("MAE ($)",  mae,  help="Mean Absolute Error – lower is better")

        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(y=actual, name="Actual",    line=dict(color="#00b4d8")))
        fig_pred.add_trace(go.Scatter(y=preds,  name="Predicted", line=dict(color="#f77f00", dash="dash")))
        fig_pred.update_layout(xaxis_title="Days (Validation)", yaxis_title="Price ($)",
                                height=400, template="plotly_dark")
        st.plotly_chart(fig_pred, use_container_width=True)

        # ── Future Prediction ──────────────────────────────
        st.subheader(f"🔮 Next {future_days} Days Forecast")

        close_vals = df["Close"].values.reshape(-1, 1)
        scaler_temp = scaler
        scaled_all  = scaler_temp.transform(close_vals)
        last_seq    = scaled_all[-lookback:]              # shape (lookback, 1)

        future_prices = predict_future(model, last_seq, scaler, days=future_days)
        future_dates  = pd.date_range(start=df.index[-1] + timedelta(days=1),
                                       periods=future_days, freq="B")   # Business days

        fig_fut = go.Figure()
        fig_fut.add_trace(go.Scatter(x=df.index[-90:], y=df["Close"].squeeze().tail(90),
                                      name="Historical (last 90d)", line=dict(color="#00b4d8")))
        fig_fut.add_trace(go.Scatter(x=future_dates, y=future_prices,
                                      name="Forecast", line=dict(color="#f77f00", dash="dash")))
        fig_fut.update_layout(xaxis_title="Date", yaxis_title="Price ($)",
                               height=400, template="plotly_dark")
        st.plotly_chart(fig_fut, use_container_width=True)

    elif "model" not in st.session_state:
        st.info("👈 Click **Fetch & Train** first to run the model.")

# ===========================================================
# TAB 3 – PORTFOLIO
# ===========================================================
with tab3:
    st.subheader("💼 My Portfolio")

    if "portfolio" not in st.session_state or len(st.session_state.portfolio) == 0:
        st.info("Add stocks using the sidebar ➕")
    else:
        portfolio = st.session_state.portfolio
        rows = []

        for item in portfolio:
            try:
                data = fetch_stock_data(item["Ticker"],
                                         date.today() - timedelta(days=5),
                                         date.today())
                current = float(data["Close"].squeeze().iloc[-1])
            except Exception:
                current = item["Buy ($)"]   # fallback if fetch fails

            invested  = item["Qty"] * item["Buy ($)"]
            current_v = item["Qty"] * current
            gain_pct  = round((current - item["Buy ($)"]) / item["Buy ($)"] * 100, 2)

            rows.append({
                "Ticker"         : item["Ticker"],
                "Qty"            : item["Qty"],
                "Buy Price ($)"  : item["Buy ($)"],
                "Current ($)"    : round(current, 2),
                "Invested ($)"   : round(invested, 2),
                "Current Value ($)": round(current_v, 2),
                "Gain/Loss (%)"  : gain_pct
            })

        pf_df = pd.DataFrame(rows)
        st.dataframe(pf_df, use_container_width=True)

        total_invested = pf_df["Invested ($)"].sum()
        total_current  = pf_df["Current Value ($)"].sum()
        total_gain_pct = round((total_current - total_invested) / total_invested * 100, 2)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Invested",     f"${total_invested:,.2f}")
        c2.metric("Current Value",      f"${total_current:,.2f}")
        c3.metric("Overall Gain/Loss",  f"{total_gain_pct}%",
                  delta=f"{total_gain_pct}%")

        # Pie chart
        st.subheader("🥧 Portfolio Breakdown")
        fig_pie = go.Figure(go.Pie(
            labels=pf_df["Ticker"],
            values=pf_df["Current Value ($)"],
            hole=0.4
        ))
        fig_pie.update_layout(height=400, template="plotly_dark")
        st.plotly_chart(fig_pie, use_container_width=True)

        if st.button("🗑️ Clear Portfolio"):
            st.session_state.portfolio = []
            st.rerun()
