import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Risk Analysis", layout="wide")

st.title("Stock Risk Analysis Application")
st.write("Enter a stock ticker to perform risk analysis based on historical data.")

# Sidebar for user inputs
st.sidebar.header("Settings")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL")
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today"))
confidence_level = st.sidebar.slider("VaR Confidence Level (%)", min_value=90.0, max_value=99.9, value=95.0, step=0.1)

if st.sidebar.button("Analyze"):
    with st.spinner("Fetching data..."):
        try:
            # Fetch data
            stock_data = yf.download(ticker, start=start_date, end=end_date)

            if stock_data.empty:
                st.error("No data found for the given ticker and date range. Please check the inputs.")
            else:
                st.success(f"Data fetched successfully for {ticker}")

                # Use close for analysis (yfinance sometimes doesn't have Adj Close by default anymore depending on version/ticker)
                if 'Adj Close' in stock_data.columns.get_level_values(0):
                    prices = stock_data['Adj Close']
                else:
                    prices = stock_data['Close']

                # Squeeze to a Series if it's a DataFrame (happens with multiindex columns in newer yfinance)
                if isinstance(prices, pd.DataFrame):
                    prices = prices.squeeze()

                # Calculate daily returns
                returns = prices.pct_change().dropna()

                # Risk Metrics
                # 1. Volatility
                daily_volatility = returns.std()
                annual_volatility = daily_volatility * np.sqrt(252)

                # 2. Maximum Drawdown
                cumulative_returns = (1 + returns).cumprod()
                rolling_max = cumulative_returns.cummax()
                drawdown = cumulative_returns / rolling_max - 1
                max_drawdown = drawdown.min()

                # 3. Value at Risk (VaR)
                var_threshold = norm.ppf(1 - confidence_level / 100)
                mean_return = returns.mean()
                var = -(mean_return + var_threshold * daily_volatility)

                # Display metrics
                st.header("Risk Metrics")
                col1, col2, col3 = st.columns(3)

                ann_vol_val = float(annual_volatility)
                max_dd_val = float(max_drawdown)
                var_val = float(var)

                col1.metric("Annualized Volatility", f"{ann_vol_val:.2%}")
                col2.metric("Maximum Drawdown", f"{max_dd_val:.2%}")
                col3.metric(f"Daily VaR ({confidence_level}%)", f"{var_val:.2%}")

                # Visualizations
                st.header("Visualizations")

                # Price Chart
                st.subheader(f"{ticker} Historical Prices")
                st.line_chart(prices)

                # Drawdown Chart
                st.subheader(f"{ticker} Drawdown")
                st.line_chart(drawdown * 100) # Show as percentage

                # Returns distribution
                st.subheader(f"{ticker} Daily Returns Distribution")
                fig, ax = plt.subplots(figsize=(10, 6))
                returns.hist(bins=50, ax=ax, alpha=0.7)
                ax.set_title("Distribution of Daily Returns")
                ax.set_xlabel("Daily Return")
                ax.set_ylabel("Frequency")
                st.pyplot(fig)

        except Exception as e:
            st.error(f"An error occurred: {e}")
