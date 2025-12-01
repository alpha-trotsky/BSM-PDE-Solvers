import numpy as np
import pandas as pd
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.stats import norm
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Crank–Nicolson finite-difference solver for Black–Scholes
# ----------------------------------------------------------------------
def crank_nicolson_bs(
    option_type,
    strike,
    maturity,
    sigma,
    r,
    n_space=200,
    n_time=300,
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



# ----------------------------------------------------------------------
# Example usage
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # parameters
    K = 100.0
    sigma = 0.2
    r = 0.1
    T = 10
    S0 = 100.0
    option_type = "put"   # or "call"

    # solve PDE with Crank–Nicolson
    grid_df = crank_nicolson_bs(
        option_type=option_type,
        strike=K,
        maturity=T,
        sigma=sigma,
        r=r,
        n_space=200,
        n_time=300,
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
