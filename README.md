# BSM PDE Solvers

Numerical analysis of the Black–Scholes–Merton (BSM) partial differential equation for European option pricing. Implements and benchmarks four methods — binomial trees, Crank–Nicolson finite differences, Fourier spectral, and Monte Carlo — comparing convergence rates, computational efficiency, and Greeks accuracy against the closed-form analytical solution.

*Final project for MAT292 (Ordinary Differential Equations & Dynamical Systems) — Aleksandr Beliaev, Charlotte Winter, Angelina Yee, Samuel Zanbiloiwcz.*

---

## Methods

| Method | Approach | Key characteristic |
|---|---|---|
| **Binomial Tree** | Cox–Ross–Rubinstein lattice | Reliable Greeks via early-node finite differences; supports American exercise |
| **Crank–Nicolson** | Semi-implicit finite-difference PDE solver | Second-order accurate in time and space; sparse tridiagonal system |
| **Fourier Spectral** | FFT-based frequency-domain evolution | Exact analytic time-stepping; spectral convergence for smooth payoffs |
| **Monte Carlo** | Geometric Brownian Motion path simulation | O(N⁻¹/²) convergence; seeded bump-and-reprice for stable Greeks |

Greeks (Delta, Gamma, Vega) are computed for every method and validated against the closed-form BSM formulas.

---

## Repository structure

```
BSM-PDE-Solvers/
├── Numerical_Methods/
│   ├── Analytical_bsm.py          # Closed-form BSM price, Greeks, and surface plots
│   ├── Binomial_trees.py          # CRR binomial tree — pricing, convergence, Greeks
│   ├── Crank_Nicolson.py          # CN finite-difference PDE solver
│   ├── Fourier_Spectral_Method.py # FFT-based spectral solver
│   ├── Monte_Carlo.py             # GBM path simulation and MC Greeks
│   └── Result_representation.py  # Cross-method convergence and Greeks comparisons
└── BSM_Numerical_Methods.pdf      # Full report with derivations and results
```

---

## Requirements

Python 3.9+ with the standard scientific stack:

```
numpy
scipy
matplotlib
pandas
```

Install with:

```bash
pip install numpy scipy matplotlib pandas
```

---

## Running the code

Each module is self-contained and runnable. The `if __name__ == "__main__"` block in each file demonstrates its primary functionality.

```bash
# Analytical reference — option surface and all five Greeks
python Numerical_Methods/Analytical_bsm.py

# Binomial tree — pricing, convergence analysis, Greeks vs BSM
python Numerical_Methods/Binomial_trees.py

# Crank–Nicolson — PDE solve, value surface heatmap, convergence, Greeks
python Numerical_Methods/Crank_Nicolson.py

# Fourier spectral — spectral solve, pointwise error, convergence
python Numerical_Methods/Fourier_Spectral_Method.py

# Monte Carlo — path simulation, convergence sweep, Greeks curves
python Numerical_Methods/Monte_Carlo.py
```

Cross-method comparison plots (combined convergence curves, Vega vs σ across all four methods) are generated from `Result_representation.py`, which must be run from inside `Numerical_Methods/` so that the relative imports resolve:

```bash
cd Numerical_Methods
python Result_representation.py
```

---

## Key findings

- **Fourier spectral** achieves the steepest error reduction per unit computation time for smooth payoffs, exploiting exact analytic time-stepping in frequency space and avoiding time-discretisation error entirely.
- **Binomial trees** produce the most stable Greeks, particularly Gamma and Vega, and extend naturally to American exercise with no structural changes to the solver.
- **Crank–Nicolson** delivers second-order accuracy for prices but exhibits oscillations in higher-order derivatives (Gamma) near the strike at coarse grids.
- **Monte Carlo** converges at the expected O(N⁻¹/²) rate; variance in finite-difference Greek estimates is suppressed by fixing the RNG seed across bumped evaluations.

Full derivations, convergence plots, and a discussion of method-specific numerical challenges (Gibbs oscillations, boundary layers, stochastic variance) are in `BSM_Numerical_Methods.pdf`.

---

## Authors

Aleksandr Beliaev · Charlotte Winter · Angelina Yee · Samuel Zanbiloiwcz
