"""Plot Monte Carlo convergence against the Black–Scholes benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt

from src import black_scholes_price, monte_carlo_price


def main() -> None:
    parameters = {
        "initial_price": 100.0,
        "strike": 105.0,
        "rate": 0.05,
        "volatility": 0.20,
        "maturity": 1.0,
    }
    path_counts = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]

    estimates = []
    lower_bounds = []
    upper_bounds = []

    for paths in path_counts:
        result = monte_carlo_price(
            **parameters,
            paths=paths,
            option_type="call",
            seed=42,
        )
        estimates.append(result.price)
        lower_bounds.append(result.confidence_interval_95[0])
        upper_bounds.append(result.confidence_interval_95[1])

    benchmark = black_scholes_price(**parameters, option_type="call")

    plt.figure(figsize=(9, 5))
    plt.plot(path_counts, estimates, marker="o", label="Monte Carlo estimate")
    plt.fill_between(
        path_counts,
        lower_bounds,
        upper_bounds,
        alpha=0.20,
        label="95% confidence interval",
    )
    plt.axhline(
        benchmark,
        color="black",
        linestyle="--",
        label=f"Black–Scholes = {benchmark:.4f}",
    )
    plt.xscale("log")
    plt.xlabel("Number of simulated paths (log scale)")
    plt.ylabel("European call price")
    plt.title("Monte Carlo convergence")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    output_path = Path("results") / "convergence.png"
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=180)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()

