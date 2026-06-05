"""
Crank–Nicolson finite-difference solver for the Black–Scholes PDE.

Provides `crank_nicolson_bs` to compute the option value surface V(S,t),
helpers to interpolate and extract Greeks, convergence utilities, and
plotting helpers used by the project's result visualization drivers.
"""

import numpy as np
import pandas as pd
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import norm
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

def crank_nicolson_bs(
    option_type,
    strike,
    maturity,
    sigma,
    r,
    n_space,
    n_time,
    S_min=None,
    S_max=None,
):
    """
    Price a European call or put under Black–Scholes using a Crank–Nicolson
    finite-difference scheme.

    Parameters
    ----------
    option_type : {"call", "put"}
        Type of option to price.
    strike : float
        Strike price K.
    maturity : float
        Time to maturity T (in years).
    sigma : float
        Volatility of the underlying.
    r : float
        Risk-free interest rate (continuously compounded).
    n_space : int
        Number of asset-price steps (M).
    n_time : int
        Number of time steps (N).
    S_min, S_max : float, optional
        Lower and upper bounds of the asset-price grid. If not provided,
        a simple choice based on the strike is used (K/3, 2K).

    Returns
    -------
    pd.DataFrame
        DataFrame whose rows index asset prices and columns index time,
        containing the option value on the (S, t) grid.
    """

    # validate option type
    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    # ----- spatial and temporal grids -----
    if S_min is None:
        S_min = strike / 3.0
    if S_max is None:
        S_max = 2.0 * strike

    dS = (S_max - S_min) / n_space
    dt = maturity / n_time

    # asset-price grid S_0, ..., S_M
    S_vals = np.linspace(S_min, S_max, n_space + 1)
    # time grid t_0=0, ..., t_N=T
    t_vals = np.linspace(0.0, maturity, n_time + 1)

    # option value grid V[j, n] ≈ V(S_j, t_n)
    V = np.zeros((n_space + 1, n_time + 1))

    # ----- terminal condition (payoff at t = T) -----
    if option_type == "call":
        payoff = np.maximum(S_vals - strike, 0.0)
    else:  # put
        payoff = np.maximum(strike - S_vals, 0.0)

    V[:, -1] = payoff

    # ----- boundary conditions in S -----
    # Use asymptotic BS behaviour at the boundaries.
    tau = maturity - t_vals  # time-to-maturity for each column

    if option_type == "call":
        # near S = 0, call ~ 0
        V[0, :] = 0.0
        # for large S, call ~ S - K e^{-rτ}
        V[-1, :] = S_max - strike * np.exp(-r * tau)
    else:
        # near S = 0, put ~ K e^{-rτ}
        V[0, :] = strike * np.exp(-r * tau)
        # for large S, put ~ 0
        V[-1, :] = 0.0

    # ----- Crank–Nicolson coefficients -----
    S = S_vals
    alpha = 0.25 * dt * ( (sigma**2) * (S**2) / dS**2 - r * S / dS )
    beta  = -0.5 * dt * ( (sigma**2) * (S**2) / dS**2 + r )
    gamma = 0.25 * dt * ( (sigma**2) * (S**2) / dS**2 + r * S / dS )


    # interior nodes: j = 1, ..., M-1
    # Left-hand (matrix A) and right-hand (matrix B) operators:
    A = diags(
        [-alpha[2:], 1.0 - beta[1:n_space], -gamma[1:n_space]],
        offsets=[-1, 0, 1],
        shape=(n_space - 1, n_space - 1),
    ).tocsc()

    B = diags(
        [alpha[2:], 1.0 + beta[1:n_space], gamma[1:n_space]],
        offsets=[-1, 0, 1],
        shape=(n_space - 1, n_space - 1),
    ).tocsc()

    # ----- time stepping: go backwards from T to 0 -----
    for n in range(n_time - 1, -1, -1):
        # right-hand side using known values at time level n+1
        rhs = B.dot(V[1:n_space, n + 1])

        # incorporate boundary conditions at j = 0 and j = M
        rhs[0]  += alpha[1] * (V[0, n] + V[0, n + 1]) - alpha[0] * V[0, n + 1]
        rhs[-1] += gamma[n_space - 1] * (V[n_space, n] + V[n_space, n + 1])

        # solve the tridiagonal system for interior points
        V[1:n_space, n] = spsolve(A, rhs)

    # ----- wrap result in a DataFrame -----
    time_cols = np.round(t_vals, 3)
    asset_index = np.round(S_vals, 3)

    option_df = pd.DataFrame(V, index=asset_index, columns=time_cols)
    return option_df


# ----------------------------------------------------------------------
# Helpers: interpolation + analytical Black–Scholes
# ----------------------------------------------------------------------
def interpolate_price(option_df, S0):
    """
    Interpolate the option value at current asset price S0 and t=0.
    t=0 is the first column of option_df.
    """
    S_vals = option_df.index.values
    V0 = option_df.iloc[:, 0].values  # column at t=0
    return np.interp(S0, S_vals, V0)


def black_scholes_price(S, K, T, r, sigma, option_type="call"):
    """
    Closed-form Black–Scholes solution for European call/put.
    """
    option_type = option_type.lower()
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

# ----------------------------------------------------------------------
# Heatmap plotting
# ----------------------------------------------------------------------
def plot_heatmap(option_df, title="Option Value Heatmap"):
    """
    Visualize the option value grid as a heatmap.
    Rows: asset prices
    Columns: time
    """
    S_vals = option_df.index.values
    S_vals = np.log(S_vals)
    t_vals = option_df.columns.values
    V = option_df.values

    plt.figure(figsize=(10, 6))

    # imshow with explicit extent so axes show S and t
    plt.imshow(
        V,
        aspect="auto",
        origin="lower",
        extent=[t_vals[0], t_vals[-1], S_vals[0], S_vals[-1]],
    )
    cbar = plt.colorbar()
    cbar.set_label("Option Value")

    plt.xlabel("Time")
    plt.ylabel("Underlying Asset Price")
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_cn_vs_bs_t0(option_df, K, T, r, sigma, option_type, S0=None):
    """
    Compare Crank–Nicolson and analytical Black–Scholes prices at t = 0
    across all asset prices in the grid.
    """
    # Grid in S from the CN solution
    S_vals = option_df.index.values
    # CN prices at t = 0 (first column)
    V_cn_t0 = option_df.iloc[:, 0].values

    # Analytical BS prices at t = 0 for same S grid
    V_bs_t0 = black_scholes_price(
        S=S_vals, K=K, T=T, r=r, sigma=sigma, option_type=option_type
    )

    plt.figure(figsize=(8, 5))
    plt.plot(S_vals, V_cn_t0, label="Crank–Nicolson (t=0)", linewidth=2)
    plt.plot(S_vals, V_bs_t0, "--", label="Black–Scholes (t=0)", linewidth=2)

    # Optionally mark current spot S0
    if S0 is not None:
        # interpolate CN price at S0
        cn_S0 = np.interp(S0, S_vals, V_cn_t0)
        bs_S0 = black_scholes_price(
            S=S0, K=K, T=T, r=r, sigma=sigma, option_type=option_type
        )
        plt.scatter([S0], [cn_S0], marker="o", color="black", zorder=5,
                    label=f"CN at S0={S0}")
        plt.scatter([S0], [bs_S0], marker="x", color="red", zorder=5,
                    label=f"BS at S0={S0}")

    plt.xlabel("Asset Price S")
    plt.ylabel("Option Value at t = 0")
    plt.title(f"{option_type.capitalize()} Option: CN vs Black–Scholes at t = 0")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
# ---------------------------- CONVERGENCE ANALYSIS ------------------------------------------
from time import perf_counter

def cn_convergence_analysis(
    option_type, S0, K, T, r, sigma,
    n_space_list,
    n_time_rule=lambda M: int(1.5*M),   # couple N to M by default
    repeats=3,
    warmup=True,
    S_min=None,
    S_max=None,
):
    """
    Returns:
        M_arr      : (m,)  spatial steps (n_space)
        N_arr      : (m,)  time steps used
        times      : (m,)  seconds (median over repeats)
        errors     : (m,)  abs error vs BS truth at (S0, t=0)
        estimates  : (m,)  CN price at (S0, t=0) (median over repeats)
    """
    true_price = black_scholes_price(S0, K, T, r, sigma, option_type=option_type)

    # Warmup to reduce first-run timing noise
    if warmup:
        _ = crank_nicolson_bs(
            option_type=option_type, strike=K, maturity=T, sigma=sigma, r=r,
            n_space=max(50, int(n_space_list[0])), n_time=max(50, int(n_time_rule(n_space_list[0]))),
            S_min=S_min, S_max=S_max
        )

    M_out, N_out, times, errors, estimates = [], [], [], [], []

    for M in n_space_list:
        N = int(n_time_rule(M))
        run_times, run_estimates = [], []

        for _ in range(repeats):
            t0 = perf_counter()

            grid_df = crank_nicolson_bs(
                option_type=option_type,
                strike=K,
                maturity=T,
                sigma=sigma,
                r=r,
                n_space=int(M),
                n_time=int(N),
                S_min=S_min,
                S_max=S_max,
            )
            est = interpolate_price(grid_df, S0)

            t1 = perf_counter()

            run_times.append(t1 - t0)
            run_estimates.append(est)

        t_med = float(np.median(run_times))
        est_med = float(np.median(run_estimates))

        M_out.append(float(M))
        N_out.append(float(N))
        times.append(t_med)
        estimates.append(est_med)
        errors.append(abs(est_med - true_price))

    return (
        np.array(M_out),
        np.array(N_out),
        np.array(times),
        np.array(errors),
        np.array(estimates),
    )

# Plotting Convergence 

def plot_convergence(M_arr, times, errors, title_prefix="CN Convergence"):
    # Error vs steps
    plt.figure(figsize=(7,5))
    plt.loglog(M_arr, errors, marker="o")
    plt.xlabel("n_space (M)")
    plt.ylabel("Absolute error at (S0,t=0)")
    plt.title(f"{title_prefix}: error vs n_space")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Error vs time
    plt.figure(figsize=(7,5))
    plt.loglog(times, errors, marker="o")
    plt.xlabel("Runtime (seconds)")
    plt.ylabel("Absolute error at (S0,t=0)")
    plt.title(f"{title_prefix}: error vs runtime")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

#-------------------------COMPUTING GREEKS------------------------------

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# -----------------------------
# Closed-form BS Greeks (arrays)
# -----------------------------
def bs_greeks_arrays(S_grid, K, T, r, sigma, option_type="call"):
    S = np.asarray(S_grid, dtype=float)
    option_type = option_type.lower()

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    pdf = norm.pdf(d1)

    if option_type == "call":
        delta = norm.cdf(d1)
    else:  # put
        delta = norm.cdf(d1) - 1.0

    gamma = pdf / (S * sigma * np.sqrt(T))
    vega  = S * pdf * np.sqrt(T)  # per 1.0 vol (not per 1%)
    return delta, gamma, vega


# ------------------------------------------
# CN Greeks vs S from the t=0 price slice
# ------------------------------------------
def cn_price_t0_curve(option_type, K, T, r, sigma, n_space, n_time, S_min, S_max):
    """
    Run the Crank–Nicolson solver and return the option value at t=0.

    Returns
    -------
    S_grid : ndarray, shape (n_space+1,)
        Asset-price grid.
    V0 : ndarray, shape (n_space+1,)
        Option value at t=0 on that grid.
    """
    option_df = crank_nicolson_bs(
        option_type=option_type,
        strike=K,
        maturity=T,
        sigma=sigma,
        r=r,
        n_space=int(n_space),
        n_time=int(n_time),
        S_min=float(S_min),
        S_max=float(S_max),
    )
    S_grid = option_df.index.values.astype(float)
    V0 = option_df.iloc[:, 0].values.astype(float)  # t=0 column
    return S_grid, V0


def greeks_from_price_curve(S_grid, V0):
    """
    Central-difference delta/gamma across the grid.
    Uses np.gradient which handles edges gracefully and is 2nd order in interior.
    Returns:
        delta (M+1,), gamma (M+1,)
    """
    S = np.asarray(S_grid, dtype=float)
    V = np.asarray(V0, dtype=float)

    # First derivative dV/dS
    delta = np.gradient(V, S, edge_order=2)
    # Second derivative d^2V/dS^2
    gamma = np.gradient(delta, S, edge_order=2)
    return delta, gamma


def cn_greeks_arrays_vs_S(
    option_type, K, T, r, sigma,
    n_space, n_time,
    S_min, S_max,
    vol_bump=1e-3
):
    """
    Compute CN-based Greeks arrays vs S on the CN grid:
      - delta, gamma from spatial derivatives of V(S, t=0)
      - vega via bump-and-reprice in sigma on the same (S_min,S_max,n_space,n_time)

    Returns:
      S_grid, delta, gamma, vega
    """
    # Base solve -> V0(S)
    S_grid, V0 = cn_price_t0_curve(option_type, K, T, r, sigma, n_space, n_time, S_min, S_max)
    delta, gamma = greeks_from_price_curve(S_grid, V0)

    # Vega requires two additional PDE solves
    S_up, V0_up = cn_price_t0_curve(option_type, K, T, r, sigma + vol_bump, n_space, n_time, S_min, S_max)
    S_dn, V0_dn = cn_price_t0_curve(option_type, K, T, r, sigma - vol_bump, n_space, n_time, S_min, S_max)

    # Sanity: grids should match (they will with same params)
    if not (np.allclose(S_grid, S_up) and np.allclose(S_grid, S_dn)):
        raise RuntimeError("CN grids for sigma±bump do not match. Ensure identical S_min/S_max/n_space.")

    vega = (V0_up - V0_dn) / (2.0 * vol_bump)
    return S_grid, delta, gamma, vega


# ------------------------------------------
# Plot: exact 3-panel style (like your MC fig)
# ------------------------------------------
def plot_cn_greeks_vs_bs(
    option_type, K, T, r, sigma,
    grid_coarse=(120, 160),
    grid_fine=(300, 450),
    S_min=None,
    S_max=None,
    vol_bump=1e-3,
):
    """
    Produces 3-panel figure:
      Delta vs S, Gamma vs S, Vega vs S
    with lines:
      CN cheap (coarse grid), CN expensive (fine grid), BSM truth
    """
    # Choose consistent domain (important for clean overlays)
    if S_min is None:
        S_min = K / 5.0
    if S_max is None:
        S_max = 4.5 * K

    M_lo, N_lo = grid_coarse
    M_hi, N_hi = grid_fine

    # CN coarse + fine
    S_lo, d_lo, g_lo, v_lo = cn_greeks_arrays_vs_S(
        option_type, K, T, r, sigma, M_lo, N_lo, S_min, S_max, vol_bump=vol_bump
    )
    S_hi, d_hi, g_hi, v_hi = cn_greeks_arrays_vs_S(
        option_type, K, T, r, sigma, M_hi, N_hi, S_min, S_max, vol_bump=vol_bump
    )

    # BS "truth" evaluated on BOTH grids (so it overlays perfectly)
    d_bs_lo, g_bs_lo, v_bs_lo = bs_greeks_arrays(S_lo, K, T, r, sigma, option_type=option_type)
    d_bs_hi, g_bs_hi, v_bs_hi = bs_greeks_arrays(S_hi, K, T, r, sigma, option_type=option_type)

    # ---- Plot in your 3-panel style ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # Delta
    ax = axes[0]
    ax.plot(S_lo, d_lo, label=f"CN cheap (M={M_lo}, N={N_lo})")
    ax.plot(S_hi, d_hi, label=f"CN expensive (M={M_hi}, N={N_hi})")
    # Plot BS on fine grid so it's smooth
    ax.plot(S_hi, d_bs_hi, "--", label="BSM truth")
    ax.set_title("Delta vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Delta")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Gamma
    ax = axes[1]
    ax.plot(S_lo, g_lo, label=f"CN cheap (M={M_lo}, N={N_lo})")
    ax.plot(S_hi, g_hi, label=f"CN expensive (M={M_hi}, N={N_hi})")
    ax.plot(S_hi, g_bs_hi, "--", label="BSM truth")
    ax.set_title("Gamma vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Gamma")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Vega
    ax = axes[2]
    ax.plot(S_lo, v_lo, label=f"CN cheap (M={M_lo}, N={N_lo})")
    ax.plot(S_hi, v_hi, label=f"CN expensive (M={M_hi}, N={N_hi})")
    ax.plot(S_hi, v_bs_hi, "--", label="BSM truth")
    ax.set_title("Vega vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Vega")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # parameters
    S0 = 100
    K = 100
    r = 0.03
    sigma = 0.2
    T = 1.0

    option_type = "call"   # or "call"
    n_space=200
    n_time=300

    
    

    # solve PDE with Crank–Nicolson
    grid_df = crank_nicolson_bs(
        option_type=option_type,
        strike=K,
        maturity=T,
        sigma=sigma,
        r=r,
        n_space=n_space,
        n_time=n_time,
    )

    # interpolate fair price at S0, t=0
    CN_price = interpolate_price(grid_df, S0)

    # closed-form Black–Scholes price
    BS_price = black_scholes_price(
        S=S0, K=K, T=T, r=r, sigma=sigma, option_type=option_type
    )

    print("=== OPTION PRICE COMPARISON ===")
    print(f"Crank–Nicolson Price:   {CN_price:.6f}")
    print(f"Black–Scholes Formula:  {BS_price:.6f}")
    print(f"Absolute Error:         {abs(CN_price - BS_price):.6f}")

    # plot heatmap of the whole V(S, t) surface
    plot_heatmap(grid_df, title=f"{option_type.capitalize()} Option Value Heatmap")

    plot_cn_vs_bs_t0(
        option_df=grid_df,
        K=K,
        T=T,
        r=r,
        sigma=sigma,
        option_type=option_type,
        S0=S0,
    )
    # Convergence analysis 
    M_list = [50, 80, 120, 180, 250, 350]
    M_arr, N_arr, times, errors, estimates = cn_convergence_analysis(
        option_type, S0, K=K, T=T, r=r, sigma=sigma,
        n_space_list=M_list,
        n_time_rule=lambda M: int(1.5*M),
        repeats=3
    )
    plot_convergence(M_arr, times, errors, title_prefix="Crank–Nicolson")
    # Plot Greeks
    plot_cn_greeks_vs_bs(
        option_type=option_type,
        K=K, T=T, r=r, sigma=sigma,
        grid_coarse=(120, 160),
        grid_fine=(300, 450),
        S_min=None,
        S_max=None,
        vol_bump=1e-3,
    )
