import numpy as np
import matplotlib.pyplot as plt
from math import sqrt, erf

"""
GOAL:
    - Analyze the BSM PDE using Fourier Spectral Methods (FSM) and plot how it compares to the analytical solution.
    - The FSM (as described in our report) leverages Fourier space to convert derivitves into simple
    algebraic equations.

PLOTS:
    - analytical BSM equation solution
    - Pointwise error between analytical and FSM
    - Convergence of the FSM with varied Fourier modes (N)    

ASSUMPTIONS:
    - European call option BSE PDE
    - Log-price cange of variables: x = ln(S) (see report)
    - Truncates the domain to (x_min, x_max)
"""

# --------PART 1: Analytical BSM Solution To Compare With--------

"""
This section will create and solve the BSM PDE using the well-known analytical solution

    (1) _norm_cdf computes the standard normal CDF (only used in the analytical soln)

    (2) black_scholes_calls computes the analytical BSM price for a EU call
"""

def _norm_cdf(x: float) -> float:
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


def Fourier_convergence_analysis():
    """
    Run a basic convergence study:
    increase N (Fourier modes) and see how the max error vs analytical solution behaves.

    (This should show that more modes will converge better)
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
    compare_spectral_to_analytic(N=2**10, make_plots=True)
    Fourier_convergence_analysis()
