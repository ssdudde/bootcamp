import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from quantum_logic import build_qcbm, get_quantum_samples, calculate_quantum_var
from datetime import datetime, timedelta

# Set page config
st.set_page_config(page_title="Quantum Stock Risk Analysis using QCBM", layout="wide")

st.title("Quantum Stock Risk Analysis using QCBM")
st.markdown("### Amrita QuantumLeap Bootcamp 2026 Hackathon")

# --- Dynamic User Input ---
st.sidebar.header("Stock Parameters")
ticker = st.sidebar.text_input("Stock Ticker", value="AAPL", help="e.g., AAPL, NVDA, TSLA")
end_date = datetime.now()
start_date = end_date - timedelta(days=2*365) # 2 years of data

@st.cache_data
def load_data(ticker_symbol, start, end):
    data = yf.download(ticker_symbol, start=start, end=end)
    return data

try:
    with st.spinner(f"Fetching data for {ticker}..."):
        df = load_data(ticker, start_date, end_date)
        if df.empty:
            st.error(f"No data found for ticker {ticker}. Please try another one.")
            st.stop()
except Exception as e:
    st.error(f"Error fetching data: {e}")
    st.stop()

# --- Data Processing ---
# Calculate daily returns
df['Returns'] = df['Close'].pct_change()
df = df.dropna()
returns = df['Returns'].values

# Calculate historical mean (mu) and volatility (sigma)
mu = np.mean(returns)
sigma = np.std(returns)

st.sidebar.subheader("Historical Data Stats (Daily)")
st.sidebar.write(f"**Mean (μ):** {mu:.4f}")
st.sidebar.write(f"**Volatility (σ):** {sigma:.4f}")

# --- Classical Benchmarking ---
# Historical VaR (95%)
historical_var_95 = -np.percentile(returns, 5)

# Parametric VaR (95%)
# Using normal distribution
z_score_95 = norm.ppf(0.05)
parametric_var_95 = -(mu + z_score_95 * sigma)

# --- Quantum Engine ---
with st.spinner("Building and running Quantum Circuit Born Machine (QCBM)..."):
    qc = build_qcbm(mu, sigma)
    counts = get_quantum_samples(qc, shots=1024)
    quantum_var_95, mapped_samples = calculate_quantum_var(counts, returns)

# --- Visual Deliverables ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Quantum Circuit")
    st.markdown("Here is the 4-qubit Quantum Circuit Born Machine used for generating probability distributions.")
    # Draw circuit and display in Streamlit
    fig_circuit = qc.draw(output='mpl')
    st.pyplot(fig_circuit)

with col2:
    st.subheader("Risk Distribution Comparison")
    st.markdown("Comparing Classical Historical Returns vs. Quantum Generated Returns")
    fig_dist, ax = plt.subplots(figsize=(8, 5))

    # Plot classical histogram
    ax.hist(returns, bins=50, density=True, alpha=0.5, label='Classical Historical', color='blue')

    # Plot quantum histogram
    ax.hist(mapped_samples, bins=50, density=True, alpha=0.5, label='Quantum QCBM', color='orange')

    # Add VaR lines
    ax.axvline(-historical_var_95, color='blue', linestyle='dashed', linewidth=2, label=f'Hist VaR: {-historical_var_95:.4f}')
    ax.axvline(-quantum_var_95, color='orange', linestyle='dashed', linewidth=2, label=f'Quant VaR: {-quantum_var_95:.4f}')

    ax.set_title(f"Return Distributions for {ticker}")
    ax.set_xlabel("Daily Returns")
    ax.set_ylabel("Frequency / Probability Density")
    ax.legend()
    st.pyplot(fig_dist)

st.markdown("---")

# --- Metric Cards ---
st.subheader("Value at Risk (VaR) Analysis (95% Confidence)")
col_m1, col_m2, col_m3 = st.columns(3)

diff_hist_quant = ((quantum_var_95 - historical_var_95) / historical_var_95) * 100
diff_param_quant = ((quantum_var_95 - parametric_var_95) / parametric_var_95) * 100

with col_m1:
    st.metric(label="Historical VaR (95%)", value=f"{historical_var_95*100:.2f}%")
with col_m2:
    st.metric(label="Parametric VaR (95%)", value=f"{parametric_var_95*100:.2f}%")
with col_m3:
    # Use the difference from Historical as the delta
    st.metric(label="Quantum QCBM VaR (95%)", value=f"{quantum_var_95*100:.2f}%", delta=f"{diff_hist_quant:.2f}% from Hist")

# Displaying difference to Parametric as an extra info
st.write(f"The Quantum VaR differs from the Classical Parametric VaR by **{diff_param_quant:.2f}%**. This difference highlights the 'Quantum Advantage' of capturing non-normal market behaviors modeled through true quantum randomness rather than standard classical curve fitting.")

# --- Educational Content ---
st.markdown("---")
st.subheader("Educational Deep Dive")

with st.expander("The Born Rule and Probability Amplitudes"):
    st.markdown("""
    ### The Born Rule
    In quantum mechanics, the **Born Rule** states that the probability of measuring a quantum state is given by the square of the magnitude of its probability amplitude.

    In this application, our **Quantum Circuit Born Machine (QCBM)** prepares a parameterized quantum state. When we measure the qubits (our 1024 shots), the frequency of observing each specific binary state (like `0101`) is directly determined by the Born Rule. We map these binary states to the stock's return ranges, allowing the probability amplitudes to naturally shape the stock's simulated return frequencies.
    """)

with st.expander("Modeling Market Correlations with CNOT Gates"):
    st.markdown("""
    ### Entanglement and Market Correlations
    In our circuit, we use **CNOT (Controlled-NOT)** gates to entangle the qubits.

    **Why is this important for finance?**
    Classical models often assume variables are independent or linearly correlated (like the Parametric VaR using standard deviations). However, real markets have complex, non-linear dependencies (e.g., when a market crashes, correlation across stocks spikes to 1).

    By entangling qubits with CNOT gates, the states of the qubits become intrinsically linked. This quantum entanglement serves as a powerful model for complex market correlations, allowing our QCBM to generate rich, non-linear distributions that classical parametric fits often miss.
    """)

st.success("Application ready for live demo!")
