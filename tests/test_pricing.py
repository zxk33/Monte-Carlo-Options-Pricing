from math import exp

import pytest

from src import black_scholes_price, monte_carlo_price, simulate_terminal_prices


PARAMETERS = {
    "initial_price": 100.0,
    "strike": 105.0,
    "rate": 0.05,
    "volatility": 0.20,
    "maturity": 1.0,
}


def test_simulation_is_reproducible() -> None:
    first = simulate_terminal_prices(100, 0.05, 0.20, 1, 1_000, seed=7)
    second = simulate_terminal_prices(100, 0.05, 0.20, 1, 1_000, seed=7)
    assert (first == second).all()


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_is_close_to_black_scholes(option_type: str) -> None:
    estimate = monte_carlo_price(
        **PARAMETERS,
        paths=500_000,
        option_type=option_type,
        seed=42,
    )
    benchmark = black_scholes_price(**PARAMETERS, option_type=option_type)
    assert abs(estimate.price - benchmark) < 0.10


def test_black_scholes_put_call_parity() -> None:
    call = black_scholes_price(**PARAMETERS, option_type="call")
    put = black_scholes_price(**PARAMETERS, option_type="put")

    parity_right_side = (
        PARAMETERS["initial_price"]
        - PARAMETERS["strike"]
        * exp(-PARAMETERS["rate"] * PARAMETERS["maturity"])
    )
    assert call - put == pytest.approx(parity_right_side)


def test_invalid_option_type_is_rejected() -> None:
    with pytest.raises(ValueError):
        monte_carlo_price(**PARAMETERS, option_type="invalid")  # type: ignore[arg-type]

