"""Core functions for pricing European options."""

from dataclasses import dataclass
from math import erf, exp, log, sqrt
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class MonteCarloResult:
    """Summary statistics returned by the Monte Carlo estimator."""

    price: float
    standard_error: float
    confidence_interval_95: tuple[float, float]
    paths: int


def _validate_inputs(
    initial_price: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity: float,
) -> None:
    if initial_price <= 0:
        raise ValueError("initial_price must be positive")
    if strike <= 0:
        raise ValueError("strike must be positive")
    if volatility < 0:
        raise ValueError("volatility cannot be negative")
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    if not np.isfinite(rate):
        raise ValueError("rate must be finite")


def simulate_terminal_prices(
    initial_price: float,
    rate: float,
    volatility: float,
    maturity: float,
    paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate terminal stock prices under risk-neutral GBM."""

    if initial_price <= 0:
        raise ValueError("initial_price must be positive")
    if volatility < 0:
        raise ValueError("volatility cannot be negative")
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    if paths <= 1:
        raise ValueError("paths must be greater than 1")

    rng = np.random.default_rng(seed)
    normal_shocks = rng.standard_normal(paths)

    drift = (rate - 0.5 * volatility**2) * maturity
    diffusion = volatility * np.sqrt(maturity) * normal_shocks

    return initial_price * np.exp(drift + diffusion)


def monte_carlo_price(
    initial_price: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity: float,
    paths: int = 100_000,
    option_type: OptionType = "call",
    seed: int | None = 42,
) -> MonteCarloResult:
    """Estimate a European option price and its 95% confidence interval."""

    _validate_inputs(initial_price, strike, rate, volatility, maturity)
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    terminal_prices = simulate_terminal_prices(
        initial_price,
        rate,
        volatility,
        maturity,
        paths,
        seed,
    )

    if option_type == "call":
        payoffs = np.maximum(terminal_prices - strike, 0.0)
    else:
        payoffs = np.maximum(strike - terminal_prices, 0.0)

    discounted_payoffs = np.exp(-rate * maturity) * payoffs
    price = float(np.mean(discounted_payoffs))
    standard_error = float(np.std(discounted_payoffs, ddof=1) / np.sqrt(paths))

    margin = 1.96 * standard_error
    confidence_interval = (price - margin, price + margin)

    return MonteCarloResult(
        price=price,
        standard_error=standard_error,
        confidence_interval_95=confidence_interval,
        paths=paths,
    )


def _normal_cdf(value: float) -> float:
    """Cumulative distribution function of a standard normal variable."""

    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def black_scholes_price(
    initial_price: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity: float,
    option_type: OptionType = "call",
) -> float:
    """Calculate the analytical Black–Scholes price of a European option."""

    _validate_inputs(initial_price, strike, rate, volatility, maturity)
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    if volatility == 0:
        terminal_price = initial_price * exp(rate * maturity)
        if option_type == "call":
            payoff = max(terminal_price - strike, 0.0)
        else:
            payoff = max(strike - terminal_price, 0.0)
        return exp(-rate * maturity) * payoff

    d1 = (
        log(initial_price / strike)
        + (rate + 0.5 * volatility**2) * maturity
    ) / (volatility * sqrt(maturity))
    d2 = d1 - volatility * sqrt(maturity)

    if option_type == "call":
        return (
            initial_price * _normal_cdf(d1)
            - strike * exp(-rate * maturity) * _normal_cdf(d2)
        )

    return (
        strike * exp(-rate * maturity) * _normal_cdf(-d2)
        - initial_price * _normal_cdf(-d1)
    )

