# Monte Carlo Options Pricing Engine

A compact Python project that prices European call and put options by simulating
stock prices under geometric Brownian motion (GBM).

The project began as an exercise in using probability and Python to model asset
prices. It now compares Monte Carlo estimates with the analytical Black–Scholes
price and illustrates how the simulation converges as the number of paths grows.

## What the model does

Under the risk-neutral model,

$$
S_T = S_0 \exp\left(\left(r-\frac{1}{2}\sigma^2\right)T
+\sigma\sqrt{T}Z\right),
\qquad Z\sim N(0,1).
$$

For a European call, the terminal payoff is

$$
\max(S_T-K,0).
$$

The option value is estimated by averaging the simulated payoffs and discounting
them back to today:

$$
V_0 \approx e^{-rT}\frac{1}{N}\sum_{i=1}^{N}\text{payoff}_i.
$$

The put calculation uses $\max(K-S_T,0)$ instead.

## Features

- Vectorised GBM simulation with NumPy
- European call and put pricing
- Reproducible simulations using a random seed
- 95% Monte Carlo confidence intervals
- Analytical Black–Scholes benchmark
- Convergence experiment and plot
- Automated tests for core financial relationships

## Project structure

```text
.
├── src/
│   ├── __init__.py
│   └── pricing.py
├── tests/
│   └── test_pricing.py
├── convergence.py
├── run_demo.py
└── requirements.txt
```

## Run it

Create a virtual environment and install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the pricing demonstration:

```bash
python run_demo.py
```

Run the convergence experiment:

```bash
python convergence.py
```

Run the tests:

```bash
pytest
```

## Example parameters

The demonstration uses:

| Parameter | Value |
|---|---:|
| Initial stock price, $S_0$ | 100 |
| Strike price, $K$ | 105 |
| Risk-free rate, $r$ | 5% |
| Volatility, $\sigma$ | 20% |
| Time to maturity, $T$ | 1 year |
| Simulated paths | 100,000 |

The Monte Carlo estimate should be close to the Black–Scholes value, with the
analytical value normally lying inside or near the reported confidence interval.

## Limitations and possible extensions

The model assumes constant volatility and interest rates, frictionless markets,
and lognormally distributed stock prices. Natural extensions include variance
reduction, path-dependent options, implied volatility experiments, and
calibration using market data.

## Skills demonstrated

Python, NumPy, probability, stochastic modelling, numerical methods,
Black–Scholes option pricing, statistical estimation, visualisation, and testing.

