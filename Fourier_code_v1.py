"""
Ok so basically, what we're tryna do is take this horrible PDE and break it 
down into a bunch of easy steps. We do this by leveraging the Fourier space.

In the Fourier space, instead of derivitives being defined as finite differences
(rise of run type deal), we use the fact that d/dx (exp(ikx)) will
easily result in ik*exp(ikx) and woah this is just multipleication. 
multipliocation is easy and EXACT, which we can use to do derivitives a hell
of a lot more easily.

This simplification is nice, because (1) the error (for smooth function 
and in this case we're using sines and cosines due to the exp(ix) stuff) 
decays exponentially (spectral accuracy is what we'd call it). (2) derivitives
are exact. and (3) the PDE will decouple; which is breaking up into N tiny
1-mode ODE's that are not interrelated!

ASSUMPTIONS AND SHIT:
    - European call option BSE PDE
    - uses log-price swaperoo: x = ln(S) 
    - solves u_t = au_xx + bu_x -ru with FFT (this is the log-space PDE)
    - uses exact time evolution in Fourier space (no time steps -- look into!!)

In the end, this code applies the Fourier Spectral method to the vanilla BSE
PDE, and plots three things:
    (1) Plot of analytical vs Spectral
    (2) Pointwise error
    (3) Convergence of Fourier

"""


import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, erf

# --------PART 1: ANALYTICAL BSEM FORMULA AS DEFAULT--------

def _norm_cdf(x: float) -> float:
    """Standard normal CDF using the error function."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))
#this comes from the analytical solution to the BSE PDE -- it
#makes assumptions and is derived from integrating the lognormal
#PDF which forces you to use the CDF which is just a formula

def black_scholes_call(S, K, r, sigma, T):
    """
    Analytical Black–Scholes price for a European call.

    Parameters
    ----------
    S : float or np.ndarray
        Current underlying price(s).
    K : float
        Strike price.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity.

    Returns
    -------
    C : float or np.ndarray
        Call option price(s).
    """
    S = np.asarray(S, dtype=float)

    # If T = 0, price is just the payoff.
    if T <= 0:
        return np.maximum(S - K, 0.0)

    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    N = np.vectorize(_norm_cdf)
    return S * N(d1) - K * np.exp(-r * T) * N(d2)


# ---------------------------------------------------------------------
# 2. Fourier spectral Black–Scholes solver
# ---------------------------------------------------------------------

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
    Solve the Black–Scholes PDE with a Fourier spectral method
    for a European call option.

    Parameters
    ----------
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    T : float
        Time to maturity.
    N : int, optional
        Number of spatial grid points / Fourier modes.
    xmin, xmax : float, optional
        Bounds of the log-price domain x in [xmin, xmax].
        The corresponding S-grid is S = exp(x).
    method : {"exact", "backward_euler"}
        How to evolve in time in Fourier space:
        - "exact": closed-form evolution exp(-lambda * T)
        - "backward_euler": implicit stepping (for teaching stability)

    Returns
    -------
    S : np.ndarray, shape (N,)
        Asset price grid at t = 0.
    V : np.ndarray, shape (N,)
        Option value V(S, 0) on that grid.
    """
    # 1. Spatial grid in x and corresponding S
    x = np.linspace(xmin, xmax, N, endpoint=False)
    dx = (xmax - xmin) / N
    S = np.exp(x)

    # 2. Terminal condition at t = T (call payoff)
    u_T = np.maximum(S - K, 0.0)

    # 3. Fourier frequencies (wave numbers)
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
    u_0 = np.fft.ifft(u_hat_0).real  # discard numerical imaginary noise

    # u(x,0) = V(S,0)
    V = u_0
    return S, V


# ---------------------------------------------------------------------
# 3. Helper: interpolate price at a single S0
# ---------------------------------------------------------------------

def price_at(S_grid, V_grid, S0):
    """
    Interpolate the option value at a specific underlying price S0
    from the spectral grid.
    """
    return float(np.interp(S0, S_grid, V_grid))


# ---------------------------------------------------------------------
# 4. Comparison: spectral vs analytical on same grid
# ---------------------------------------------------------------------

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
    on the same S-grid and return the maximum error.

    Returns
    -------
    S : np.ndarray
        Price grid.
    V_spectral : np.ndarray
        Spectral PDE solution on S.
    V_analytic : np.ndarray
        Analytical BS solution on S.
    max_error : float
        Max absolute difference |V_spectral - V_analytic|.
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


# ---------------------------------------------------------------------
# 5. Simple convergence test when run as a script
# ---------------------------------------------------------------------

def demo_convergence():
    """
    Run a basic convergence study:
    increase N and see how the max error vs analytical solution behaves.
    """
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0

    Ns = [2**8, 2**9, 2**10, 2**11]
    max_errors = []

    for N in Ns:
        _, _, _, max_err = compare_spectral_to_analytic(
            K=K, r=r, sigma=sigma, T=T, N=N, make_plots=False
        )
        max_errors.append(max_err)

    # Plot error vs N (log scale)
    plt.figure()
    plt.semilogy(Ns, max_errors, marker="o")
    plt.xlabel("N (number of Fourier modes)")
    plt.ylabel("Max absolute error")
    plt.title("Convergence of Fourier spectral solver")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    # When you run: python spectral_bsm.py
    # it will:
    # 1) show spectral vs analytic for a single N
    # 2) show convergence as N increases.
    compare_spectral_to_analytic(N=2**10, make_plots=True)
    demo_convergence()
