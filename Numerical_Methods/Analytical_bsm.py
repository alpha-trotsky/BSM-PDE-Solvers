import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# ------------------- Parameters -------------------
# S     : spot (current) price of the underlying asset
# K     : strike price of the option
# T     : time to maturity in years
# r     : continuously compounded risk-free interest rate
# sigma : volatility (standard deviation of log-returns, annualized)

S = 100      # Current stock price
K = 120      # Strike price
T = 1.0      # Time to maturity (in years)
r = 0.03     # Risk-free interest rate
sigma = 0.8  # Volatility of the underlying stock

# ------------------ Analytical BSM Solution ------------------

def bsm_call_price(S, K, T, r, sigma):
    """
    Analytical Black-Scholes-Merton price of a European call option.

    Inputs
    ------
    S     : float
        Current underlying asset price
    K     : float
        Strike price
    T     : float
        Time to maturity (in years)
    r     : float
        Risk-free interest rate (continuously compounded)
    sigma : float
        Volatility of the underlying asset

    Output
    ------
    call_price : float
        Present value of the European call option
    """
    d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

def bsm_put_price(S, K, T, r, sigma):
    """
    Analytical Black-Scholes-Merton price of a European put option.

    Inputs and outputs are analogous to `bsm_call_price`, but for a put payoff.
    """
    d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return put_price

# ------------------ BSM Greeks and Surface Computation ------------------

def bsm_d1_d2(S, K, tau, r, sigma):
    """
    Compute the Black-Scholes d1 and d2 terms.

    Inputs
    ------
    S     : float or ndarray
        Underlying price(s)
    K     : float
        Strike price
    tau   : float or ndarray
        Time to maturity (T − t), must be positive
    r     : float
        Risk-free interest rate
    sigma : float
        Volatility

    Output
    ------
    d1, d2 : floats or ndarrays
        Standard Black-Scholes auxiliary variables
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return d1, d2

def bsm_price(S, K, tau, r, sigma, option_type="call"):
    """
    Unified Black-Scholes price for call or put options.

    Inputs
    ------
    S           : float or ndarray
        Underlying price(s)
    K           : float
        Strike price
    tau         : float or ndarray
        Time to maturity
    r           : float
        Risk-free interest rate
    sigma       : float
        Volatility
    option_type : str
        'call' or 'put'

    Output
    ------
    price : float or ndarray
        Option value(s) at given inputs
    """
    d1, d2 = bsm_d1_d2(S, K, tau, r, sigma)
    if option_type.lower() == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
    else:
        return K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)

def bsm_greeks(S, K, tau, r, sigma, option_type="call"):
    """
    Compute Black-Scholes Greeks for a European option.

    Inputs
    ------
    S           : float or ndarray
        Underlying price(s)
    K           : float
        Strike price
    tau         : float or ndarray
        Time to maturity
    r           : float
        Risk-free interest rate
    sigma       : float
        Volatility
    option_type : str
        'call' or 'put'

    Outputs
    -------
    delta : sensitivity to underlying price
    gamma : second derivative w.r.t. underlying price
    vega  : sensitivity to volatility (per unit volatility, not 1%)
    theta : sensitivity to time (per year)
    rho   : sensitivity to interest rate
    """
    d1, d2 = bsm_d1_d2(S, K, tau, r, sigma)

    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)

    # Delta: ∂V/∂S
    if option_type.lower() == "call":
        delta = cdf_d1
    else:
        delta = cdf_d1 - 1.0

    # Gamma: ∂²V/∂S² (identical for calls and puts)
    gamma = pdf_d1 / (S * sigma * np.sqrt(tau))

    # Vega: ∂V/∂σ (per 1.0 change in volatility)
    vega = S * pdf_d1 * np.sqrt(tau)

    # Theta and Rho depend on option type
    if option_type.lower() == "call":
        theta = -(S * pdf_d1 * sigma) / (2*np.sqrt(tau)) - r*K*np.exp(-r*tau)*cdf_d2
        rho   = K * tau * np.exp(-r*tau) * cdf_d2
    else:
        theta = -(S * pdf_d1 * sigma) / (2*np.sqrt(tau)) + r*K*np.exp(-r*tau)*norm.cdf(-d2)
        rho   = -K * tau * np.exp(-r*tau) * norm.cdf(-d2)

    return delta, gamma, vega, theta, rho


# ------------------ V(S,t) surface + Greeks plots ------------------

def analytic_vega_vs_sigma(S0, K, T, r, sigma_grid):
    """
    Compute analytic Black-Scholes vega across a volatility grid.

    Inputs
    ------
    S0         : float
        Fixed underlying price
    K          : float
        Strike price
    T          : float
        Time to maturity
    r          : float
        Risk-free interest rate
    sigma_grid : array-like
        Volatility values to evaluate vega at

    Output
    ------
    vegas : ndarray
        Vega values corresponding to `sigma_grid`
    """
    sigma_grid = np.asarray(sigma_grid, dtype=float)
    vegas = np.empty_like(sigma_grid, dtype=float)
    for i, s in enumerate(sigma_grid):
        s = max(s, 1e-12)  # numerical safeguard
        d1 = (np.log(S0 / K) + (r + 0.5 * s**2) * T) / (s * np.sqrt(T))
        vegas[i] = S0 * norm.pdf(d1) * np.sqrt(T)
    return vegas


def plot_vega_vs_volatility_analytic(S0, K, T, r, sigma_min=0.01, sigma_max=1.5, n=60):
    """
    Plot analytic Black-Scholes vega as a function of volatility.

    Inputs control the volatility range and resolution.
    No value is returned; this function produces a plot.
    """
    sigma_grid = np.linspace(sigma_min, sigma_max, n)
    vegas = analytic_vega_vs_sigma(S0, K, T, r, sigma_grid)

    plt.figure(figsize=(8, 5))
    plt.plot(sigma_grid, vegas, '-k')
    plt.xlabel('Volatility (sigma)')
    plt.ylabel('Vega (per unit vol)')
    plt.title(f'Analytic BSM Vega vs Volatility (S={S0}, K={K}, T={T})')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    # Example: analytic vega vs volatility
    plot_vega_vs_volatility_analytic(S, K, T, r, sigma_min=0.01, sigma_max=1.5, n=80)

    # Option type used for all surfaces and slices below
    option_type_surface = "call"  

    # Grid definitions for underlying price and time
    S_min, S_max = 1e-6, 3*K     
    nS = 200
    nt = 120

    S_grid = np.linspace(S_min, S_max, nS)
    t_grid = np.linspace(0.0, T, nt)           # calendar time
    tau_grid = np.clip(T - t_grid, 1e-6, None) # time to maturity

    # 2D mesh for surface evaluation
    S_mesh, t_mesh = np.meshgrid(S_grid, t_grid)
    tau_mesh = np.clip(T - t_mesh, 1e-6, None)

    # Option value surface V(S,t)
    V_mesh = bsm_price(S_mesh, K, tau_mesh, r, sigma, option_type=option_type_surface)

    # ---- 3D surface plot of option value
    from mpl_toolkits.mplot3d import Axes3D  

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(S_mesh, t_mesh, V_mesh, linewidth=0, antialiased=True, alpha=0.9)
    ax.set_title(f"BSM {option_type_surface.capitalize()} Price Surface V(S,t)")
    ax.set_xlabel("Stock price S")
    ax.set_ylabel("Time t (years)")
    ax.set_zlabel("Option value V")
    plt.show()

    # ---- 2D price slices at selected times
    slice_times = [0.0, 0.25*T, 0.5*T, 0.75*T, 0.95*T]
    plt.figure(figsize=(10,6))
    for tt in slice_times:
        tau = max(T - tt, 1e-6)
        V_slice = bsm_price(S_grid, K, tau, r, sigma, option_type=option_type_surface)
        plt.plot(S_grid, V_slice, label=f"t={tt:.2f} (tau={tau:.2f})")
    plt.title(f"BSM {option_type_surface.capitalize()} Price Slices")
    plt.xlabel("S")
    plt.ylabel("V(S,t)")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.show()

    # ---- Greeks as functions of S at selected times
    greek_names = ["Delta", "Gamma", "Vega", "Theta", "Rho"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes = axes.flatten()

    for gi, gname in enumerate(greek_names):
        ax = axes[gi]
        for tt in slice_times:
            tau = max(T - tt, 1e-6)
            delta, gamma, vega, theta, rho = bsm_greeks(
                S_grid, K, tau, r, sigma, option_type=option_type_surface
            )
            g = [delta, gamma, vega, theta, rho][gi]
            ax.plot(S_grid, g, label=f"t={tt:.2f}")
        ax.set_title(f"{gname} vs S")
        ax.set_xlabel("S")
        ax.set_ylabel(gname)
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend()

    # hide the unused subplot
    axes[-1].axis("off")
    plt.tight_layout()
    plt.show()
