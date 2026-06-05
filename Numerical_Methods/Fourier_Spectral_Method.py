"""
Fourier spectral solver for the Black–Scholes–Merton PDE.

Applies a change of variables x = ln(S) to convert the BSM PDE to one with
constant coefficients, then evolves each Fourier mode analytically in time
(no time-stepping error). An exponential spectral filter suppresses Gibbs
oscillations near the option payoff discontinuity.

Provides:
  - spectral_black_scholes_call : core FFT-based solver
  - fourier_convergence_analysis : error vs N and vs wall-clock time
  - spectral_call_greeks_vs_S_stable : filtered Delta/Gamma/Vega curves
  - compare_spectral_to_analytic : pointwise accuracy against closed-form BSM

Assumptions: European call option; periodic domain truncated to (xmin, xmax).
"""

import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, erf
from time import perf_counter
from scipy.stats import norm

# --------PART 1: Analytical BSM Solution To Compare With--------

"""
This section will create and solve the BSM PDE using the well-known analytical solution

    (1) _norm_cdf computes the standard normal CDF (only used in the analytical soln)

    (2) black_scholes_calls computes the analytical BSM price for a EU call
"""

def _norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function (scalar).

    Implemented via the error function for speed and to avoid scipy dependency
    inside tight inner loops.
    """
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))

def black_scholes_call(S, K, r, sigma, T):
    """
    Parameters:
        - S: The current underlying stock price(s) as a float or np.ndarray
        - K: The call strike price as a float
        - r: The risk-free interest rate as a float
        - sigma: the volitility as a float
        - T: time to maturity (when the option strikes), as a float

    Returns:
        - C: The call option price(s) as a float or np.ndarray
    """
    S = np.asarray(S, dtype=float)  # ensures that input is a Numpy array (so everything can be vectorized)

    # If T = 0, price is just the payoff
    if T <= 0:
        return np.maximum(S - K, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    N = np.vectorize(_norm_cdf) #allows our cdf funtion to work on arrays

    return S * N(d1) - K * np.exp(-r * T) * N(d2) # The known analytical solution

# --------PART 2: Fourier Spectral Methods BSM Solver --------
"""
This section directly applies the FSM algorithm outlined in the report, follow comments.
"""

def spectral_black_scholes_call(
    K: float,
    r: float,
    sigma: float,
    T: float,
    N: int = 2**10,
    xmin: float = -5.0,
    xmax: float = 5.0,
    method: str = "exact"
):
    """
    Parameters
        - K: The call strike price as a float
        - r: The risk-free interest rate as a float
        - sigma: The volatility as a float
        - T: Time to maturity
        - N: Number of spatial grid points (FOURIER MODES) as int
        - x_minm x_max: truncated bounds of the log-price domain x as floats
            the corresponding S-grid is S = exp(x)
        - method: How to evolve in time in Fourier space {"exact", "backward_euler"}
                - "exact": closed-form evolution exp(-lambda * T)
                - "backward_euler": implicit stepping (for teaching stability)
    Returns:
        - S: np.ndarray, shape (N,)
            Asset price grid at t = 0.
        - V: np.ndarray, shape (N,)
            Option value V(S, 0) on that grid.
    """
    # 1. Spatial grid in x and corresponding S
    x = np.linspace(xmin, xmax, N, endpoint=False)
    dx = (xmax - xmin) / N
    S = np.exp(x)

    # 2. Terminal condition at t = T (call payoff)
    u_T = np.maximum(S - K, 0.0)

    # 3. Fourier frequencies (wave numbers k)
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)

    # 4. PDE coefficients in log-space: u_t = a u_xx + b u_x - r u
    a = 0.5 * sigma**2
    b = r - 0.5 * sigma**2
    lam = a * k**2 - 1j * b * k + r  # spectral symbol for each mode

    # 5. Transform terminal condition to Fourier space
    u_hat_T = np.fft.fft(u_T)

    # 6. Time evolution in Fourier space from T to 0
    if method == "exact":
        # Closed-form evolution of each Fourier mode
        u_hat_0 = u_hat_T * np.exp(-lam * T)
    elif method == "backward_euler":
        dt = 1e-3
        nsteps = int(T / dt)
        denom = 1.0 + dt * lam
        u_hat = u_hat_T.copy()
        for _ in range(nsteps):
            u_hat /= denom
        u_hat_0 = u_hat
    else:
        raise ValueError("method must be 'exact' or 'backward_euler'")

    # 7. Inverse FFT to get solution at t = 0 in x-space
    u_0 = np.fft.ifft(u_hat_0).real  # discard numerical imaginary noise component

    # u(x,0) = V(S,0)
    V = u_0
    return S, V

# --------PART 3: Helper Function: Interpolating Price at a Single S0--------

def price_at(S_grid, V_grid, S0):
    """
    Interpolate the option value at a specific underlying price S0
    from the spectral grid.
    """
    return float(np.interp(S0, S_grid, V_grid))

# --------PART 4: Comparision Plot: FSM vs Analytical--------

def compare_spectral_to_analytic(
    K=100.0,
    r=0.05,
    sigma=0.2,
    T=1.0,
    N=2**10,
    xmin=None,
    xmax=None,
    method="exact",
    make_plots=True,
):
    """
    Compute both spectral and analytical Black–Scholes prices
    on the same S-grid and return the absolute maximum error as |V_spectral - V_analytic|

    Returns:
        - S: Price grid as a np.ndarray
        - V_spectral: FSM PDE solution on S as a np.ndarray
        - V_analytic: Analytical PDE solution on S as a np.ndarray
        - max_error: The maximum absolute difference as a float
    """
    # Choose x-range based on K if none given
    if xmin is None:
        xmin = np.log(K / 4.0)
    if xmax is None:
        xmax = np.log(4.0 * K)

    # Spectral PDE solution
    S, V_spectral = spectral_black_scholes_call(
        K, r, sigma, T, N=N, xmin=xmin, xmax=xmax, method=method
    )

    # Analytical solution evaluated on the same S-grid
    V_analytic = black_scholes_call(S, K, r, sigma, T)

    # Error
    error = np.abs(V_spectral - V_analytic)
    max_error = np.max(error)

    print(f"N = {N}, max error = {max_error:.4e}")

    if make_plots:
        # Plot price curves
        plt.figure()
        plt.plot(S, V_analytic, label="Analytical Black–Scholes")
        plt.plot(S, V_spectral, "--", label=f"Spectral (N={N})")
        plt.xlabel("S")
        plt.ylabel("Call price")
        plt.title("Spectral PDE solution vs analytical Black–Scholes")
        plt.legend()
        plt.grid(True)

        # Plot pointwise error
        plt.figure()
        plt.plot(S, error)
        plt.xlabel("S")
        plt.ylabel("Absolute error")
        plt.title("Pointwise error |V_spectral - V_analytic|")
        plt.grid(True)

        plt.show()

    return S, V_spectral, V_analytic, max_error

# --------PART 5: Basic Convergence Test When Run as a Script--------

def fourier_convergence_analysis(
    S0, K, T, r, sigma,
    N_list,
    xmin=None,
    xmax=None,
    method="exact",
    repeats=3,
    warmup=True,
):
    """
    Returns:
        N_arr      : (m,)  discretization knob (# Fourier modes)
        times      : (m,)  seconds (median over repeats)
        errors     : (m,)  abs error vs BS truth at (S0, t=0)
        estimates  : (m,)  spectral price estimate at (S0, t=0) (median over repeats)
    """
    # Truth at S0
    true_price = black_scholes_call(S0, K, r, sigma, T)

    # Choose x-range if not provided (must include ln(S0) and be wide enough)
    if xmin is None:
        #xmin = np.log(K / 4.0)
        xmin = np.log(K) - 6*sigma*np.sqrt(T)
    if xmax is None:
        #xmax = np.log(4.0 * K)
        xmax = np.log(K) + 6*sigma*np.sqrt(T)

    # Warmup
    if warmup:
        _ = spectral_black_scholes_call(K, r, sigma, T, N=int(N_list[0]), xmin=xmin, xmax=xmax, method=method)

    times, errors, estimates = [], [], []

    for N in N_list:
        run_times = []
        run_estimates = []

        for _ in range(repeats):
            t0 = perf_counter()

            S_grid, V_grid = spectral_black_scholes_call(
                K=K, r=r, sigma=sigma, T=T,
                N=int(N), xmin=xmin, xmax=xmax, method=method
            )
            est = price_at(S_grid, V_grid, S0)

            t1 = perf_counter()

            run_times.append(t1 - t0)
            run_estimates.append(est)

        t_med = float(np.median(run_times))
        est_med = float(np.median(run_estimates))

        times.append(t_med)
        estimates.append(est_med)
        errors.append(abs(est_med - true_price))

    return (
        np.array(N_list, dtype=float),
        np.array(times, dtype=float),
        np.array(errors, dtype=float),
        np.array(estimates, dtype=float),
    )


def plot_convergence_fourier(N_arr, times, errors, title_prefix="Fourier Spectral"):
    # error vs discretization
    plt.figure(figsize=(7,5))
    plt.loglog(N_arr, errors, marker="o")
    plt.xlabel("N (Fourier modes)")
    plt.ylabel("Absolute error at (S0,t=0)")
    plt.title(f"{title_prefix}: error vs N")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

    # error vs time
    plt.figure(figsize=(7,5))
    plt.loglog(times, errors, marker="o")
    plt.xlabel("Runtime (seconds)")
    plt.ylabel("Absolute error at (S0,t=0)")
    plt.title(f"{title_prefix}: error vs runtime")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

#--------------------------GREEKS PLOTTING AND COMPUTATION FOR FOURIER SPECTRAL METHOD--------------------------
# -------------------------
# BSM truth (CALL greeks)
# -------------------------
def bs_call_greeks(S, K, r, sigma, T):
    """
    Closed-form Black–Scholes Delta, Gamma, and Vega for a European call (vectorized).

    Returns (delta, gamma, vega) arrays matching the shape of S.
    Vega is per unit volatility (not per 1%).
    """
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    pdf = norm.pdf(d1)
    delta = norm.cdf(d1)
    gamma = pdf / (S * sigma * np.sqrt(T))
    vega  = S * pdf * np.sqrt(T)      # per 1.0 vol
    return delta, gamma, vega


# -------------------------
# Spectral filter (kills high-k ringing)
# -------------------------
def exp_spectral_filter(k, alpha=36.0, p=8):
    """
    Smooth exponential filter:
      F(k)=exp(-alpha*(|k|/kmax)^p)
    alpha ~ 24..60, p ~ 6..12
    """
    kabs = np.abs(k)
    kmax = np.max(kabs) + 1e-12
    return np.exp(-alpha * (kabs / kmax)**p)


# -------------------------
# Fourier spectral solve + x-derivatives (filtered)
# -------------------------
def spectral_call_price_and_xderivs_filtered(
    K, r, sigma, T, N, xmin, xmax,
    method="exact",
    filter_alpha=36.0,
    filter_p=8
):
    """
    Returns arrays on x-grid:
      x, S=exp(x), u0(x), ux(x), uxx(x)
    with filtering applied to u_hat(0) BEFORE taking derivatives.
    """
    N = int(N)
    x = np.linspace(xmin, xmax, N, endpoint=False)
    dx = (xmax - xmin) / N
    S = np.exp(x)

    # terminal payoff
    uT = np.maximum(S - K, 0.0)

    # wavenumbers
    k = 2.0*np.pi*np.fft.fftfreq(N, d=dx)

    # symbol
    a = 0.5*sigma**2
    b = r - 0.5*sigma**2
    lam = a*k**2 - 1j*b*k + r

    uhatT = np.fft.fft(uT)

    # evolve back T -> 0
    if method == "exact":
        uhat0 = uhatT * np.exp(-lam*T)
    elif method == "backward_euler":
        dt = 1e-3
        nsteps = int(T/dt)
        denom = 1.0 + dt*lam
        uhat = uhatT.copy()
        for _ in range(nsteps):
            uhat /= denom
        uhat0 = uhat
    else:
        raise ValueError("method must be 'exact' or 'backward_euler'")

    # FILTER BEFORE DIFFERENTIATING
    F = exp_spectral_filter(k, alpha=filter_alpha, p=filter_p)
    uhat0_f = uhat0 * F

    # price
    u0 = np.fft.ifft(uhat0_f).real

    # x-derivs (also filtered because we filtered uhat0 already)
    ux  = np.fft.ifft((1j*k)   * uhat0_f).real
    uxx = np.fft.ifft((-(k**2))* uhat0_f).real

    return x, S, u0, ux, uxx


# -------------------------
# Greeks vs S (with cropping + vega bump)
# -------------------------
def spectral_call_greeks_vs_S_stable(
    K, r, sigma, T, N,
    S_plot_min=1e-6,
    S_plot_max=450.0,
    margin=2.0,          # widen x-domain by this many log-units on each side
    crop_frac=0.12,      # drop this fraction at EACH boundary (periodic wrap zone)
    method="exact",
    vol_bump=1e-3,
    filter_alpha=36.0,
    filter_p=8
):
    """
    Returns (S, delta, gamma, vega) on an interior-cropped grid that avoids wrap-around.
    """
    # wide x-domain around the S-range you actually want to plot
    xmin = np.log(S_plot_min) - margin
    xmax = np.log(S_plot_max) + margin

    # base sigma
    x, S, u0, ux, uxx = spectral_call_price_and_xderivs_filtered(
        K, r, sigma, T, N, xmin, xmax,
        method=method, filter_alpha=filter_alpha, filter_p=filter_p
    )

    # chain rule: S = exp(x)
    delta = ux / S
    gamma = (uxx - ux) / (S**2)

    # vega via bump-and-reprice (use SAME domain + filtering)
    _, S_up, u0_up, _, _ = spectral_call_price_and_xderivs_filtered(
        K, r, sigma + vol_bump, T, N, xmin, xmax,
        method=method, filter_alpha=filter_alpha, filter_p=filter_p
    )
    _, S_dn, u0_dn, _, _ = spectral_call_price_and_xderivs_filtered(
        K, r, sigma - vol_bump, T, N, xmin, xmax,
        method=method, filter_alpha=filter_alpha, filter_p=filter_p
    )
    vega = (u0_up - u0_dn) / (2.0 * vol_bump)

    # CROP out boundary contamination region (periodic wrap + Gibbs)
    lo = int(np.floor(crop_frac * N))
    hi = int(np.ceil((1.0 - crop_frac) * N))
    S_c = S[lo:hi]
    d_c = delta[lo:hi]
    g_c = gamma[lo:hi]
    v_c = vega[lo:hi]

    # Also restrict to exactly the S-range you want on plots (remove extra margin area)
    mask = (S_c >= S_plot_min) & (S_c <= S_plot_max)
    return S_c[mask], d_c[mask], g_c[mask], v_c[mask]


# -------------------------
# 3-panel plot (same style)
# -------------------------
def plot_fourier_greeks_three_panel_stable(
    K=100.0, r=0.05, sigma=0.2, T=1.0,
    N_cheap=512,
    N_expensive=4096,
    S_plot_min=1e-6,
    S_plot_max=450.0,
    margin=2.0,
    crop_frac=0.12,
    method="exact",
    vol_bump=1e-3,
    filter_alpha=36.0,
    filter_p=8
):
    # Fourier cheap/expensive (stable)
    S_c, d_c, g_c, v_c = spectral_call_greeks_vs_S_stable(
        K, r, sigma, T, N_cheap,
        S_plot_min=S_plot_min, S_plot_max=S_plot_max,
        margin=margin, crop_frac=crop_frac,
        method=method, vol_bump=vol_bump,
        filter_alpha=filter_alpha, filter_p=filter_p
    )
    S_e, d_e, g_e, v_e = spectral_call_greeks_vs_S_stable(
        K, r, sigma, T, N_expensive,
        S_plot_min=S_plot_min, S_plot_max=S_plot_max,
        margin=margin, crop_frac=crop_frac,
        method=method, vol_bump=vol_bump,
        filter_alpha=filter_alpha, filter_p=filter_p
    )

    # BSM truth on the expensive grid (smooth)
    d_bs, g_bs, v_bs = bs_call_greeks(S_e, K, r, sigma, T)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # Delta
    ax = axes[0]
    ax.plot(S_c, d_c, label=f"Fourier cheap (N={int(N_cheap)})")
    ax.plot(S_e, d_e, label=f"Fourier expensive (N={int(N_expensive)})")
    ax.plot(S_e, d_bs, "--", label="BSM truth")
    ax.set_title("Delta vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Delta")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Gamma
    ax = axes[1]
    ax.plot(S_c, g_c, label=f"Fourier cheap (N={int(N_cheap)})")
    ax.plot(S_e, g_e, label=f"Fourier expensive (N={int(N_expensive)})")
    ax.plot(S_e, g_bs, "--", label="BSM truth")
    ax.set_title("Gamma vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Gamma")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Vega
    ax = axes[2]
    ax.plot(S_c, v_c, label=f"Fourier cheap (N={int(N_cheap)})")
    ax.plot(S_e, v_e, label=f"Fourier expensive (N={int(N_expensive)})")
    ax.plot(S_e, v_bs, "--", label="BSM truth")
    ax.set_title("Vega vs S")
    ax.set_xlabel("S")
    ax.set_ylabel("Vega")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    compare_spectral_to_analytic(N=2**10, make_plots=True)
     # Convergence
    

    S0 = 100
    K = 100
    r = 0.03
    sigma = 0.2
    T = 1.0

    N_list = [2**8, 2**9, 2**10, 2**11, 2**12, 2**13, 2**14, 2**20]
    N_arr, times, errors, estimates = fourier_convergence_analysis(
        S0=S0, K=K, T=T, r=r, sigma=sigma,
        N_list=N_list, repeats=3, warmup=True
    )
    plot_convergence_fourier(N_arr, times, errors)
    plot_fourier_greeks_three_panel_stable(
        K=100.0, r=0.05, sigma=0.2, T=1.0,
        N_cheap=512,
        N_expensive=4096,
        S_plot_min=1e-6,
        S_plot_max=450.0,
        margin=2.5,          # if still weird, increase to 3.0
        crop_frac=0.12,      # if still weird near ends, increase to 0.18
        vol_bump=1e-3,
        filter_alpha=48.0,   # stronger filtering if gamma/vega ring
        filter_p=8
    )

