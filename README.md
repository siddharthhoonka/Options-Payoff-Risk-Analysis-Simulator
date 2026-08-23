# Options Payoff & Risk Analysis Simulator

An interactive Streamlit application for pricing European call and
put options with the Black-Scholes model and visualizing option
sensitivity, payoff/P&L profiles, break-even points, and risk-reward
outcomes for long and short positions.

## Features

- **Black-Scholes pricing engine** (`black_scholes.py`) — theoretical
  price, full Greeks (delta, gamma, vega, theta, rho), implied
  volatility solver (Newton-Raphson with bisection fallback), payoff/
  P&L functions, break-even calculation, and max loss/gain bounds.
- **Interactive controls** — spot, strike, days to expiry, risk-free
  rate, implied volatility, dividend yield, option type (call/put),
  position (long/short), and contract size, all adjustable live from
  the sidebar.
- **Payoff diagram** — profit/loss at expiry across a spot price
  range, with break-even, strike, and current-spot markers, shaded
  profit/loss regions.
- **Sensitivity analysis tabs**:
  - Volatility sensitivity (vega)
  - Time decay (theta) as expiry approaches
  - Expiry P&L vs. current mark-to-market P&L
- **Greeks panel** — per-contract Greek values (correctly sign-flipped
  for short positions) plus a chart of any Greek across the underlying
  price range.

## Setup

```bash
pip install streamlit numpy scipy matplotlib pandas
```

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`).

## Project Structure

```
options-simulator/
├── black_scholes.py   # BS pricing, Greeks, payoff/P&L, breakeven, IV solver
├── app.py               # Streamlit UI
└── requirements.txt
```

## Notes

- Assumes European-style exercise, constant volatility, no transaction
  costs, and continuous trading — standard Black-Scholes assumptions.
- Theta is reported per calendar day; vega and rho are reported per
  1-percentage-point move in volatility/rate respectively.
- You can either use the theoretical Black-Scholes premium or type in
  a market-observed premium — the P&L and break-even calculations
  update accordingly either way.
