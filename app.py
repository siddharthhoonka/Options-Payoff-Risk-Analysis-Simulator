"""
app.py
------
Options Payoff & Risk Analysis Simulator
A Streamlit application for pricing European options with Black-Scholes
and visualizing payoff/P&L profiles, break-even points, volatility
sensitivity, and Greeks for long and short positions.

Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from black_scholes import (
    bs_price,
    bs_greeks,
    position_pnl,
    breakeven_price,
    max_loss_gain,
)

st.set_page_config(page_title="Options Payoff & Risk Simulator", layout="wide")

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

# ----------------------------------------------------------------------------
# Sidebar — inputs
# ----------------------------------------------------------------------------
st.sidebar.header("Option Contract")

spot = st.sidebar.number_input("Spot Price (S)", min_value=0.01, value=100.0, step=1.0)
strike = st.sidebar.number_input("Strike Price (K)", min_value=0.01, value=100.0, step=1.0)
days_to_expiry = st.sidebar.slider("Days to Expiry", min_value=1, max_value=730, value=30)
T = days_to_expiry / 365

rate_pct = st.sidebar.slider("Risk-Free Rate (%)", min_value=0.0, max_value=10.0, value=4.0, step=0.1)
r = rate_pct / 100

vol_pct = st.sidebar.slider("Implied Volatility (%)", min_value=1.0, max_value=150.0, value=25.0, step=1.0)
sigma = vol_pct / 100

div_pct = st.sidebar.slider("Dividend Yield (%)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
q = div_pct / 100

st.sidebar.markdown("---")
st.sidebar.header("Position")
option_type = st.sidebar.radio("Option Type", ["call", "put"], horizontal=True)
position = st.sidebar.radio("Position", ["long", "short"], horizontal=True,
                             help="Long = you bought the option. Short = you wrote/sold it.")
contract_size = st.sidebar.number_input("Contracts / Multiplier", min_value=1, value=1, step=1)

st.sidebar.markdown("---")
premium_mode = st.sidebar.radio("Premium Source", ["Black-Scholes (theoretical)", "Enter manually"])

theo_price = float(bs_price(spot, strike, T, r, sigma, option_type, q))
if premium_mode == "Enter manually":
    premium = st.sidebar.number_input("Premium ($)", min_value=0.0, value=round(theo_price, 2), step=0.05)
else:
    premium = theo_price
    st.sidebar.caption(f"Theoretical B-S premium: **${theo_price:.2f}**")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📈 Options Payoff & Risk Analysis Simulator")
st.caption("European option pricing (Black-Scholes) with interactive payoff, sensitivity, and Greeks analysis.")

kpi_cols = st.columns(5)
greeks = bs_greeks(spot, strike, T, r, sigma, option_type, q)
be = breakeven_price(strike, premium, option_type)
max_loss, max_gain = max_loss_gain(strike, premium, option_type, position, contract_size)

kpi_cols[0].metric("Theoretical Price", f"${theo_price:.2f}")
kpi_cols[1].metric("Premium Used", f"${premium:.2f}")
kpi_cols[2].metric("Break-Even (Spot)", f"${be:.2f}")
kpi_cols[3].metric("Max Loss", "Unlimited" if max_loss == -np.inf else f"${max_loss:,.2f}")
kpi_cols[4].metric("Max Gain", "Unlimited" if max_gain == np.inf else f"${max_gain:,.2f}")

st.markdown("---")

# ----------------------------------------------------------------------------
# Payoff / P&L diagram
# ----------------------------------------------------------------------------
left, right = st.columns([2, 1])

with left:
    st.subheader("Profit / Loss at Expiry")

    s_lo, s_hi = spot * 0.4, spot * 1.6
    S_range = np.linspace(s_lo, s_hi, 400)
    pnl = position_pnl(S_range, strike, premium, option_type, position, contract_size)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(S_range, pnl, color="#1f77b4", linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(spot, color="grey", linestyle="--", linewidth=1, label=f"Current Spot (${spot:.2f})")
    ax.axvline(strike, color="orange", linestyle=":", linewidth=1, label=f"Strike (${strike:.2f})")

    if np.isfinite(be):
        ax.axvline(be, color="green", linestyle="-.", linewidth=1, label=f"Breakeven (${be:.2f})")

    ax.fill_between(S_range, pnl, 0, where=(pnl >= 0), color="green", alpha=0.15)
    ax.fill_between(S_range, pnl, 0, where=(pnl < 0), color="red", alpha=0.15)

    ax.set_xlabel("Underlying Price at Expiry")
    ax.set_ylabel("Profit / Loss ($)")
    ax.set_title(f"{position.title()} {option_type.title()} — K=${strike:.2f}, Premium=${premium:.2f}")
    ax.legend(loc="best", fontsize=8)
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Position Summary")
    st.write(f"**Contract:** {position.title()} 1x {option_type.title()} @ K = ${strike:.2f}")
    st.write(f"**Days to Expiry:** {days_to_expiry}")
    st.write(f"**Volatility Used:** {vol_pct:.1f}%")
    st.write(f"**Risk-Free Rate:** {rate_pct:.2f}%")
    st.markdown("##### Greeks (per contract)")
    g = greeks
    sign = 1 if position == "long" else -1
    greek_df = pd.DataFrame({
        "Greek": ["Delta", "Gamma", "Vega (per 1% IV)", "Theta (per day)", "Rho (per 1% rate)"],
        "Value": [
            f"{sign * g['delta']:.4f}",
            f"{sign * g['gamma']:.4f}",
            f"{sign * g['vega']:.4f}",
            f"{sign * g['theta']:.4f}",
            f"{sign * g['rho']:.4f}",
        ],
    })
    st.dataframe(greek_df, hide_index=True, use_container_width=True)

st.markdown("---")

# ----------------------------------------------------------------------------
# Volatility & time sensitivity
# ----------------------------------------------------------------------------
st.subheader("Sensitivity Analysis")

tab1, tab2, tab3 = st.tabs(["Volatility Sensitivity", "Time Decay", "Current vs Expiry P&L"])

with tab1:
    vol_grid = np.linspace(0.05, 1.5, 100)
    prices_by_vol = bs_price(spot, strike, T, r, vol_grid, option_type, q)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(vol_grid * 100, prices_by_vol, color="#9467bd", linewidth=2)
    ax.axvline(vol_pct, color="grey", linestyle="--", linewidth=1, label=f"Current IV ({vol_pct:.0f}%)")
    ax.set_xlabel("Implied Volatility (%)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Option Price vs. Implied Volatility (Vega Sensitivity)")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Shows how sensitive the option's theoretical price is to changes in implied volatility, "
               "holding spot, strike, and time to expiry constant.")

with tab2:
    days_grid = np.linspace(max(days_to_expiry, 1), 1, 100)
    T_grid = days_grid / 365
    prices_by_time = bs_price(spot, strike, T_grid, r, sigma, option_type, q)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(days_grid, prices_by_time, color="#d62728", linewidth=2)
    ax.invert_xaxis()
    ax.set_xlabel("Days to Expiry (counting down →)")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Time Decay (Theta) — Option Price as Expiry Approaches")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Illustrates time decay: how the option's extrinsic value erodes as expiration approaches, "
               "assuming spot and volatility stay fixed.")

with tab3:
    current_value = bs_price(S_range, strike, T, r, sigma, option_type, q)
    if position == "long":
        current_pnl = (current_value - premium) * contract_size
    else:
        current_pnl = (premium - current_value) * contract_size

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(S_range, pnl, color="#1f77b4", linewidth=2, label="P&L at Expiry")
    ax.plot(S_range, current_pnl, color="#ff7f0e", linewidth=2, linestyle="--",
            label=f"P&L Today ({days_to_expiry}d left)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(spot, color="grey", linestyle=":", linewidth=1)
    ax.set_xlabel("Underlying Price")
    ax.set_ylabel("Profit / Loss ($)")
    ax.set_title("Expiry P&L vs. Current (Mark-to-Market) P&L")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Compares the payoff diagram at expiration against the option's current theoretical "
               "P&L if closed out today — the gap between the two lines is extrinsic (time) value.")

st.markdown("---")

# ----------------------------------------------------------------------------
# Greeks across spot price (risk profile)
# ----------------------------------------------------------------------------
st.subheader("Greeks Across Underlying Price Range")

greek_choice = st.selectbox("Greek to plot", ["delta", "gamma", "vega", "theta", "rho"])
greeks_grid = bs_greeks(S_range, strike, T, r, sigma, option_type, q)
sign = 1 if position == "long" else -1
values = sign * greeks_grid[greek_choice]

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(S_range, values, color="#2ca02c", linewidth=2)
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(spot, color="grey", linestyle="--", linewidth=1, label=f"Current Spot (${spot:.2f})")
ax.axvline(strike, color="orange", linestyle=":", linewidth=1, label=f"Strike (${strike:.2f})")
ax.set_xlabel("Underlying Price")
ax.set_ylabel(greek_choice.title())
ax.set_title(f"{greek_choice.title()} vs. Underlying Price — {position.title()} {option_type.title()}")
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.markdown("---")
st.caption(
    "Built with the Black-Scholes-Merton model. Assumes European-style exercise, no transaction costs, "
    "constant volatility, and continuous trading. For educational/analytical use only — not investment advice."
)
