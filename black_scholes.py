"""
black_scholes.py
-----------------
Black-Scholes-Merton pricing and Greeks for European call and put
options, plus payoff / P&L helper functions for long and short
positions.

All functions are vectorized over `S` (spot) so they can be evaluated
across a full price grid for plotting.
"""

from __future__ import annotations
import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma, q=0.0):
    S = np.asarray(S, dtype=float)
    T = np.maximum(T, 1e-8)          # avoid div-by-zero at expiry
    sigma = np.maximum(sigma, 1e-8)  # avoid div-by-zero at zero vol
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_price(S, K, T, r, sigma, option_type="call", q=0.0):
    """
    Black-Scholes price of a European option.
    S: spot price, K: strike, T: time to expiry (years),
    r: risk-free rate (annualized, decimal), sigma: volatility (annualized, decimal),
    q: continuous dividend yield.
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    S = np.asarray(S, dtype=float)
    if option_type == "call":
        price = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    return price


def bs_greeks(S, K, T, r, sigma, option_type="call", q=0.0) -> dict:
    """Returns delta, gamma, vega, theta (per calendar day), and rho."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    S = np.asarray(S, dtype=float)
    T_safe = np.maximum(T, 1e-8)
    sigma_safe = np.maximum(sigma, 1e-8)

    pdf_d1 = norm.pdf(d1)
    disc_q = np.exp(-q * T)
    disc_r = np.exp(-r * T)

    gamma = disc_q * pdf_d1 / (S * sigma_safe * np.sqrt(T_safe))
    vega = S * disc_q * pdf_d1 * np.sqrt(T_safe) / 100  # per 1 vol point (1%)

    if option_type == "call":
        delta = disc_q * norm.cdf(d1)
        theta_annual = (
            -S * disc_q * pdf_d1 * sigma_safe / (2 * np.sqrt(T_safe))
            - r * K * disc_r * norm.cdf(d2)
            + q * S * disc_q * norm.cdf(d1)
        )
        rho = K * T_safe * disc_r * norm.cdf(d2) / 100
    elif option_type == "put":
        delta = disc_q * (norm.cdf(d1) - 1)
        theta_annual = (
            -S * disc_q * pdf_d1 * sigma_safe / (2 * np.sqrt(T_safe))
            + r * K * disc_r * norm.cdf(-d2)
            - q * S * disc_q * norm.cdf(-d1)
        )
        rho = -K * T_safe * disc_r * norm.cdf(-d2) / 100
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    theta_per_day = theta_annual / 365

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta_per_day,
        "rho": rho,
    }


def implied_volatility(market_price, S, K, T, r, option_type="call", q=0.0,
                        tol=1e-6, max_iter=100) -> float:
    """Solve for implied volatility via Newton-Raphson with a bisection fallback."""
    sigma = 0.3
    for _ in range(max_iter):
        price = bs_price(S, K, T, r, sigma, option_type, q)
        vega = bs_greeks(S, K, T, r, sigma, option_type, q)["vega"] * 100  # back to per-unit-vol
        diff = price - market_price
        if abs(diff) < tol:
            return sigma
        if vega == 0:
            break
        sigma -= diff / vega
        sigma = max(sigma, 1e-4)

    # bisection fallback if Newton-Raphson didn't converge
    lo, hi = 1e-4, 5.0
    for _ in range(200):
        mid = (lo + hi) / 2
        price = bs_price(S, K, T, r, mid, option_type, q)
        if price > market_price:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def option_payoff_at_expiry(S_range, K, option_type="call"):
    """Intrinsic value at expiry across a spot price range."""
    S_range = np.asarray(S_range, dtype=float)
    if option_type == "call":
        return np.maximum(S_range - K, 0)
    return np.maximum(K - S_range, 0)


def position_pnl(S_range, K, premium, option_type="call", position="long", contract_size=1):
    """
    Profit/loss at expiry for a single-leg position across a spot range.
    position: 'long' (bought the option) or 'short' (wrote/sold the option)
    """
    payoff = option_payoff_at_expiry(S_range, K, option_type)
    if position == "long":
        pnl = (payoff - premium) * contract_size
    elif position == "short":
        pnl = (premium - payoff) * contract_size
    else:
        raise ValueError("position must be 'long' or 'short'")
    return pnl


def breakeven_price(K, premium, option_type="call"):
    """Break-even spot price at expiry for a single-leg position."""
    if option_type == "call":
        return K + premium
    return K - premium


def max_loss_gain(K, premium, option_type="call", position="long", contract_size=1):
    """Returns (max_loss, max_gain) — may be +/- inf for uncapped legs."""
    if position == "long":
        max_loss = -premium * contract_size
        max_gain = np.inf if option_type == "call" else (K - premium) * contract_size
    else:  # short
        max_gain = premium * contract_size
        max_loss = -np.inf if option_type == "call" else -(K - premium) * contract_size
    return max_loss, max_gain
