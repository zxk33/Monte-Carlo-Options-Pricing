"""Run a simple Monte Carlo and Black–Scholes comparison."""

from src import black_scholes_price, monte_carlo_price


def main() -> None:
    parameters = {
        "initial_price": 100.0,
        "strike": 105.0,
        "rate": 0.05,
        "volatility": 0.20,
        "maturity": 1.0,
    }

    for option_type in ("call", "put"):
        estimate = monte_carlo_price(
            **parameters,
            paths=100_000,
            option_type=option_type,
            seed=42,
        )
        analytical_price = black_scholes_price(
            **parameters,
            option_type=option_type,
        )

        lower, upper = estimate.confidence_interval_95
        print(f"\n{option_type.upper()} OPTION")
        print(f"Monte Carlo price:     {estimate.price:.4f}")
        print(f"Black-Scholes price:   {analytical_price:.4f}")
        print(f"Standard error:        {estimate.standard_error:.4f}")
        print(f"95% confidence interval: [{lower:.4f}, {upper:.4f}]")


if __name__ == "__main__":
    main()

