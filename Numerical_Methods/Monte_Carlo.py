"""
Monte Carlo simulation for Black–Scholes–Merton option pricing and Greeks.

Simulates geometric Brownian motion paths using the exact GBM increment:
  S_{t+1} = S_t * exp((r - 0.5σ²)dt + σ√dt * Z)

Provides European call/put pricing via discounted mean payoff, and estimates
Delta, Gamma, and Vega through finite-difference bump-and-reprice with a fixed
RNG seed to reduce estimator variance across bumped evaluations.

Functions are written for clarity over performance; for heavy workloads consider
pathwise/likelihood-ratio gradient estimators or vectorised terminal-only simulation.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from time import perf_counter


# Monte Carlo helpers for pricing and Greeks (call options)
#
# This module contains a compact set of Monte Carlo utilities used across
# the project. Functions are written for clarity rather than maximum
# performance; heavy workloads (many paths × many S points) can be
# optimized by reusing random draws, avoiding full path storage, or using
# pathwise/likelihood-ratio gradient estimators instead of bump-and-reprice.

#Monte-Carlo simulation of the stock price based on the BSM assumptions
def simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed):
        """
        Simulate geometric Brownian motion for many paths.

        Inputs:
        - S_0: float, initial spot
        - T: float, maturity in years
        - N_paths: int, number of Monte Carlo paths to simulate
        - N_steps: int, number of time steps per path
        - r, sigma: model parameters
        - paths_graphed: int, number of paths to return for plotting (first rows)

        Outputs:
        - S: ndarray shape (N_paths, N_steps) containing full paths
        - S_graph: ndarray with first `paths_graphed` paths for quick plotting
        - S_final: ndarray length N_paths containing terminal values

        Notes:
        - Uses the exact increment for geometric Brownian motion
            S_{t+1} = S_t * exp((r - 0.5*sigma^2) dt + sigma sqrt(dt) Z)
        - Memory: stores the full path matrix which may be large for big N_paths
            and N_steps. If you only need terminal values, consider streaming.
        """
        # time increment
        dt = T / N_steps

        # allocate array for all paths; row i is path i, column t is time step t
        S = np.zeros((N_paths, N_steps))  # shape: (paths, time-steps)
        S[:, 0] = S_0

        # simulate increments using vectorized NumPy calls (fast in C)
        for t in range(0, N_steps - 1):
                # standard normal draws for this time step, one per path
                Z = np.random.normal(loc=0.0, scale=1.0, size=N_paths)
                # exact GBM update for the next time slice
                S[:, t + 1] = S[:, t] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)

        # slice the requested subset for plotting and return terminal values
        S_graph = S[:paths_graphed, :]
        S_final = S[:, N_steps - 1]
        return S, S_graph, S_final


#Option Payoff Computation
def european_option_price_mc(S_final, K, r, T):
        """
        Compute discounted Monte Carlo estimate for European call and put from
        an array of terminal prices.

        Inputs:
        - S_final: ndarray of terminal stock prices (one value per simulated path)
        - K, r, T: contract and market parameters

        Outputs:
        - call_price: discounted mean payoff for a call
        - put_price: discounted mean payoff for a put
        - call_ITM_factor: fraction of simulated paths finishing in-the-money (call)
        - put_ITM_factor: fraction in-the-money (put)

        Notes:
        - Purely a reduciton operation (no randomness), useful as a small helper
            when `S_final` is already available from a simulation routine.
        """
        call_payoff = np.maximum(S_final - K, 0.0)
        put_payoff = np.maximum(K - S_final, 0.0)

        # discounted mean payoff = Monte Carlo price
        call_price = np.mean(call_payoff) * np.exp(-r * T)
        put_price = np.mean(put_payoff) * np.exp(-r * T)

        # fraction of paths in the money (diagnostic)
        num_call_ITM = np.sum(S_final > K)
        call_ITM_factor = num_call_ITM / len(S_final)
        num_put_ITM = np.sum(S_final < K)
        put_ITM_factor = num_put_ITM / len(S_final)

        return call_price, put_price, call_ITM_factor, put_ITM_factor


# ------------------ CONVERGENCE ANALYSIS ------------------
# Analytical BSM Call Price for Comparison
def bsm_call_price(S, K, T, r, sigma):
    """Analytical Black-Scholes-Merton Call Price (vectorized).

    Inputs:
    - S: scalar or ndarray of spot values
    - K, T, r, sigma: contract and market parameters

    Output: call price(s) matching shape of S
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

#Convergence Analysis Function
#Repeats each simulation multiple times to get median time and estimate
#Warmup reduces first-run effects on timing

def mc_convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list, repeats=1, warmup=True):
    """
    Returns:
        N_paths_arr  : (m,)  # discretization knob
        times        : (m,)  # seconds (median over repeats)
        errors       : (m,)  # abs error vs BS truth
        estimates    : (m,)  # MC price estimate (median over repeats)
    """
    # analytical reference price used to compute absolute error
    C_true = bsm_call_price(S_0, K, T, r, sigma)

    # Warmup to reduce first-run effects
    if warmup:
        # warmup reduces first-call overheads (import cost, memory allocation)
        _ = simulate_stock_price(S_0, T, 200, max(5, N_steps), r, sigma, paths_graphed=0)
        _ = european_option_price_mc(np.array([S_0]), K, r, T)

    times = []
    errors = []
    estimates = []

    for N_paths in N_paths_list:
        run_times = []
        run_estimates = []

        for _ in range(repeats):
            t0 = perf_counter()

            # single-step simulate to terminal prices and compute MC price
            _, _, S_final = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed=0)
            mc_call_price, _, _, _ = european_option_price_mc(S_final, K, r, T)

            t1 = perf_counter()

            run_times.append(t1 - t0)
            run_estimates.append(mc_call_price)

        t_med = float(np.median(run_times))
        est_med = float(np.median(run_estimates))

        times.append(t_med)
        estimates.append(est_med)
        errors.append(abs(est_med - C_true))

    return (
        np.array(N_paths_list, dtype=float),
        np.array(times, dtype=float),
        np.array(errors, dtype=float),
        np.array(estimates, dtype=float),
    )



def plot_mc_convergence(N_paths_list_computed, times, errors, estimates, C_true):
    plt.figure(figsize=(10, 6))
    plt.loglog(N_paths_list_computed, errors, marker='o')
    plt.xlabel('Number of Monte Carlo Paths')
    plt.ylabel('Absolute Error in Call Price')
    plt.title('Convergence of Monte Carlo Call Price Estimate')
    plt.grid(True, which="both", ls="--")
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.loglog(times, errors, marker='o')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Absolute Error in Call Price')
    plt.title('Convergence of Monte Carlo Call Price Estimate')
    plt.grid(True, which="both", ls="--")
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(N_paths_list_computed, estimates, marker='o', label='MC Estimate')
    plt.axhline(y=C_true, color='r', linestyle='--', label='Analytical BSM Price')
    plt.xscale('log')      
    plt.xlabel('Number of Monte Carlo Paths')
    plt.ylabel('Call Price Estimate')
    plt.title('Monte Carlo Call Price Estimate vs Analytical BSM Price')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.show()

# --------------- GREEKS CALCULATION -----------------
# Call Price Function (Easier to Call than the more general european_option_price_mc function)
# Seed is used for reproducibility and noise control. For price calculations noise cancels out but it completely distorts derivatives (refer to the report for more details)
def mc_call_price(S0, K, T, r, sigma, N_steps, N_paths, seed=None):
    """
    Monte Carlo estimate of a European call price using full-path simulation.

    Inputs:
    - S0: initial spot price
    - K, T, r, sigma: contract and market params
    - N_steps: number of time steps per path
    - N_paths: number of Monte Carlo paths
    - seed: optional RNG seed for reproducibility (affects all underlying draws)

    Output: scalar call price (discounted mean payoff)

    Note: setting `seed` ensures repeatable results but using the same seed
    across bumped evaluations (for derivatives) is required to reduce noise
    in finite-difference estimates.
    """
    if seed is not None:
        np.random.seed(seed)
    _, _, S_final = simulate_stock_price(S0, T, N_paths, N_steps, r, sigma, paths_graphed=0)
    call_payoff = np.maximum(S_final - K, 0.0)
    return np.exp(-r * T) * np.mean(call_payoff)

def mc_delta_gamma(S0, K, T, r, sigma, N_steps, N_paths, dS=1.0, seed=1234):
    """
    Estimate delta and gamma at spot `S0` via central finite differences.

    Uses bump-and-reprice with the same RNG `seed` to reduce variance in
    the derivative estimates. Returns (delta, gamma).
    """
    V0 = mc_call_price(S0,     K, T, r, sigma, N_steps, N_paths, seed=seed)
    Vp = mc_call_price(S0 + dS, K, T, r, sigma, N_steps, N_paths, seed=seed)
    Vm = mc_call_price(S0 - dS, K, T, r, sigma, N_steps, N_paths, seed=seed)

    delta = (Vp - Vm) / (2.0 * dS)
    gamma = (Vp - 2.0 * V0 + Vm) / (dS**2)
    return delta, gamma

def mc_vega(S0, K, T, r, sigma, N_steps, N_paths, dSigma=0.01, seed=1234):
    """
    Estimate vega (dV/dsigma) at (S0, sigma) using symmetric bump-and-reprice.

    Uses the same RNG `seed` for the bumped evaluations to reduce estimator variance.
    Returns a scalar vega per unit vol (not per 1%).
    """
    Vp = mc_call_price(S0, K, T, r, sigma + dSigma, N_steps, N_paths, seed=seed)
    Vm = mc_call_price(S0, K, T, r, sigma - dSigma, N_steps, N_paths, seed=seed)
    return (Vp - Vm) / (2.0 * dSigma)


# Greek Curve Calculation 
def mc_vega_point(S0, K, T, r, sigma, N_steps, N_paths, dSigma=0.01, seed=1234):
    """Thin wrapper returning `mc_vega` for API symmetry with other modules."""
    return mc_vega(S0, K, T, r, sigma, N_steps, N_paths, dSigma=dSigma, seed=seed)

def mc_delta_gamma_curve(S_grid, K, T, r, sigma, N_steps, N_paths, dS=1.0, base_seed=1234):
    """
    Compute delta and gamma across a grid of spot prices by calling
    `mc_delta_gamma` at each grid point. Seeds are offset by index to
    produce independent-but-reproducible runs per grid point.

    Returns two arrays: (deltas, gammas) matching `S_grid`.
    """
    deltas = np.zeros_like(S_grid, dtype=float)
    gammas = np.zeros_like(S_grid, dtype=float)
    for i, S0 in enumerate(S_grid):
        seed = base_seed + i
        d, g = mc_delta_gamma(S0, K, T, r, sigma, N_steps, N_paths, dS=dS, seed=seed)
        deltas[i] = d
        gammas[i] = g
    return deltas, gammas

def mc_vega_curve(S_grid, K, T, r, sigma, N_steps, N_paths, dSigma=0.01, base_seed=1234):
    """
    Compute vega across a grid of spot prices using `mc_vega` at each point.
    Seeds are offset by index to avoid correlated random draws across S points.
    Returns an array of vegas matching `S_grid`.
    """
    vegas = np.zeros_like(S_grid, dtype=float)
    for i, S0 in enumerate(S_grid):
        seed = base_seed + i
        vegas[i] = mc_vega_point(S0, K, T, r, sigma, N_steps, N_paths, dSigma=dSigma, seed=seed)
    return vegas

def bsm_delta_gamma_vega_curve(S_grid, K, T, r, sigma):
    """Vectorized BSM closed-form delta, gamma, and vega over S_grid.

    Returns (delta, gamma, vega) arrays matching `S_grid`.
    """
    d1 = (np.log(S_grid / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S_grid * sigma * np.sqrt(T))
    vega = S_grid * norm.pdf(d1) * np.sqrt(T)  # per 1.0 vol unit
    return delta, gamma, vega


def analytic_vega_vs_sigma(S0, K, T, r, sigma_grid):
    """
    Analytic BSM vega as a function of volatility `sigma_grid` for fixed S0.

    Returns an array of vega values matching `sigma_grid`.
    """
    sigma_grid = np.asarray(sigma_grid, dtype=float)
    vegas = np.empty_like(sigma_grid, dtype=float)
    for i, s in enumerate(sigma_grid):
        s = max(s, 1e-12)
        d1 = (np.log(S0 / K) + (r + 0.5 * s**2) * T) / (s * np.sqrt(T))
        vegas[i] = S0 * norm.pdf(d1) * np.sqrt(T)
    return vegas


def plot_mc_vega_vs_volatility(S0, K, T, r, sigma_grid, N_steps, N_paths, dSigma=0.01, base_seed=1234):
    """Compute MC vega across `sigma_grid` and plot against analytic BSM vega.

    Uses `mc_vega` to estimate vega at each sigma point. Returns a tuple
    `(mc_vegas, analytic_vegas)` where each is a NumPy array matching
    `sigma_grid`.
    """
    sigma_grid = np.asarray(sigma_grid, dtype=float)
    mc_vegas = np.zeros_like(sigma_grid, dtype=float)
    for i, s in enumerate(sigma_grid):
        seed = int(base_seed + i)
        mc_vegas[i] = mc_vega(S0, K, T, r, s, N_steps, N_paths, dSigma=dSigma, seed=seed)

    analytic = analytic_vega_vs_sigma(S0, K, T, r, sigma_grid)

    plt.figure(figsize=(8, 5))
    plt.plot(sigma_grid, mc_vegas, marker='o', label=f"MC vega (N={N_paths})")
    plt.plot(sigma_grid, analytic, '--', label='BSM analytic vega')
    plt.xlabel('Volatility (sigma)')
    plt.ylabel('Vega (per unit vol)')
    plt.title(f'Vega vs Volatility (S={S0}, K={K}, T={T})')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.legend()
    plt.show()

    return mc_vegas, analytic

# Plotting 3 Graphs: Delta(S), Gamma(S), Vega(S) for a cheap, expensive computation and the "truth" - BSM Greeks
def plot_cheap_vs_expensive_greek_curves(
    S_grid, K, T, r, sigma, N_steps,
    cheap_N=10_000, expensive_N=200_000,
    dS=1.0, dSigma=0.01,
    base_seed=1234
):
    """Plot three-panel comparison of MC cheap vs expensive runs and BSM truth.

    Returns a tuple of three 3-element tuples: (cheap_curves, expensive_curves, truth_curves),
    where each inner tuple is (delta, gamma, vega) arrays.
    """
    # MC curves
    delta_c, gamma_c = mc_delta_gamma_curve(S_grid, K, T, r, sigma, N_steps, cheap_N, dS=dS, base_seed=base_seed)
    delta_e, gamma_e = mc_delta_gamma_curve(S_grid, K, T, r, sigma, N_steps, expensive_N, dS=dS, base_seed=base_seed)

    vega_c = mc_vega_curve(S_grid, K, T, r, sigma, N_steps, cheap_N, dSigma=dSigma, base_seed=base_seed)
    vega_e = mc_vega_curve(S_grid, K, T, r, sigma, N_steps, expensive_N, dSigma=dSigma, base_seed=base_seed)

    # Truth
    delta_t, gamma_t, vega_t = bsm_delta_gamma_vega_curve(S_grid, K, T, r, sigma)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Delta
    axes[0].plot(S_grid, delta_c, label=f"MC cheap (N={cheap_N})")
    axes[0].plot(S_grid, delta_e, label=f"MC expensive (N={expensive_N})")
    axes[0].plot(S_grid, delta_t, "--", label="BSM truth")
    axes[0].set_title("Delta vs S")
    axes[0].set_xlabel("S"); axes[0].set_ylabel("Delta")
    axes[0].grid(True, ls="--", alpha=0.5); axes[0].legend()

    # Gamma
    axes[1].plot(S_grid, gamma_c, label=f"MC cheap (N={cheap_N})")
    axes[1].plot(S_grid, gamma_e, label=f"MC expensive (N={expensive_N})")
    axes[1].plot(S_grid, gamma_t, "--", label="BSM truth")
    axes[1].set_title("Gamma vs S")
    axes[1].set_xlabel("S"); axes[1].set_ylabel("Gamma")
    axes[1].grid(True, ls="--", alpha=0.5); axes[1].legend()

    # Vega
    axes[2].plot(S_grid, vega_c, label=f"MC cheap (N={cheap_N})")
    axes[2].plot(S_grid, vega_e, label=f"MC expensive (N={expensive_N})")
    axes[2].plot(S_grid, vega_t, "--", label="BSM truth")
    axes[2].set_title("Vega vs S")
    axes[2].set_xlabel("S"); axes[2].set_ylabel("Vega")
    axes[2].grid(True, ls="--", alpha=0.5); axes[2].legend()

    plt.tight_layout()
    plt.show()

    return (delta_c, gamma_c, vega_c), (delta_e, gamma_e, vega_e), (delta_t, gamma_t, vega_t)


# One Combined Plot

def plot_delta_gamma_twin_axis(S_grid, delta, gamma, label="MC"):
    """Plot delta and gamma on a shared x-axis with twin y-axes.

    Inputs: arrays `S_grid`, `delta`, `gamma`. `label` tags the plotted series.
    Returns the created `fig` and primary `ax1`.
    """
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(S_grid, delta, label=f"{label} Delta")
    ax1.set_xlabel("S")
    ax1.set_ylabel("Delta")
    ax1.grid(True, ls="--", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(S_grid, gamma, label=f"{label} Gamma")
    ax2.set_ylabel("Gamma")

    # merge legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    plt.title(f"Delta and Gamma vs S ({label})")
    plt.show()



if __name__ == "__main__":
    #BSM inputs 
    S_0 = 100 #Current Stock Price
    K = 100 #Strike Price 
    T = 1 #Time to Maturity, in years 

    r = 0.03 #risk-free interest rate 
    sigma = 0.8 #volatility of the stock, annualized 
    N_steps = 252 # number of steps 
    N_paths = 1000 # number of runs
    paths_graphed = 1000 #number of price paths graphed 
    N_paths_list = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]
    '''
    S_simulated, S_graphed, S_final_simulated = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed)
    print(f"mean price: {np.mean(S_final_simulated)}")

    #Price Paths Plot
    plt.figure(figsize=(10, 6))
    plt.plot(S_graphed.T, color='blue', alpha=0.1)  # Transpose to plot each simulation
    plt.title('Monte Carlo Simulation of Stock Price Movement')
    plt.xlabel('Days')
    plt.ylabel('Stock Price')
    plt.show()
    # computing option prices
    mc_call_price_calculated, mc_put_price_calculated, call_fraction, put_fraction = european_option_price_mc(S_final_simulated, K, r, T)

    print(f"Monte-Carlo Call Price: {mc_call_price_calculated}")
    print(f"Monte-Carlo Put Price: {mc_put_price_calculated}")
    print(f"Fraction of Call Options In-The-Money: {call_fraction*100:.2f}%")
    print(f"Fraction of Put Options In-The-Money: {put_fraction*100:.2f}%")

    # "True" Analytical BSM Call Price for Comparison
    C_true = bsm_call_price(S_0, K, T, r, sigma)
    print(f"Analytical BSM Call Price: {C_true}")

    # Convergence Analysis 
    N_paths_list_computed, times, errors, estimates = mc_convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list, repeats=1, warmup=True)

    print(f"N_paths: {N_paths_list_computed}", f"Times: {times}", f"Errors: {errors}", f"Estimates: {estimates}")
    plot_mc_convergence(N_paths_list_computed, times, errors, estimates, C_true)
    '''
    # Greek Curves Plotting

    S_grid = np.linspace(1, 4*K, 10)   

    (cheap_curves, expensive_curves, truth_curves) = plot_cheap_vs_expensive_greek_curves(
        S_grid, K, T, r, sigma, N_steps,
        cheap_N=10_000,
        expensive_N=100_000,   
        dS=1.0,
        dSigma=0.01
    )

    delta_c, gamma_c, vega_c = cheap_curves
    delta_e, gamma_e, vega_e = expensive_curves
    delta_t, gamma_t, vega_t = truth_curves


    plot_delta_gamma_twin_axis(S_grid, delta_e, gamma_e, label="MC expensive")

    # --- Vega vs Volatility (MC vs BSM analytic) example ---
    sigma_grid = np.linspace(0.01, 1.5, 25)
    # use modest N_paths so this runs reasonably quickly for examples
    mc_vegas, analytic_vegas = plot_mc_vega_vs_volatility(S_0, K, T, r, sigma_grid, N_steps, N_paths=5000, dSigma=0.01, base_seed=2000)
