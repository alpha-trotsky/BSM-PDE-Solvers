"""
Cross-method result visualization for BSM numerical solvers.

Aggregates results from all four numerical methods (Binomial, Crank–Nicolson,
Fourier Spectral, Monte Carlo) onto shared axes for direct comparison:

  - convergence_all_methods     : error vs wall-clock time on one log-log plot
  - plot_gamma_vs_S_all_methods : Gamma curves at two maturities
  - plot_dVdS_vs_S_all_methods  : Delta curves at two maturities
  - plot_vega_vs_sigma_all_methods : Vega(σ) at specified spot prices

For method-specific experiments, run each solver module directly.
Must be executed from the Numerical_Methods/ directory so relative imports resolve.
"""
#-------------------- Result Representation for Numerical Methods --------------------#

# ------- IMPORTS -------
# Importing necessary modules from respective numerical methods to compute and compare results
from Binomial_trees import (
    binomial_tree,
    binomial_convergence_analysis,
    binomial_greeks_arrays_vs_S,
    binomial_vega,
    bs_greeks_arrays as bs_greeks_binomial,
)
from Crank_Nicolson import (
    cn_convergence_analysis,
    cn_price_t0_curve,
    greeks_from_price_curve,
    bs_greeks_arrays as bs_greeks_cn,
)
from Monte_Carlo import mc_convergence_analysis, mc_delta_gamma_curve, mc_vega
from Fourier_Spectral_Method import (
    fourier_convergence_analysis,
    spectral_call_greeks_vs_S_stable,
    bs_call_greeks as bs_greeks_fourier,
)
from Analytical_bsm import bsm_greeks, analytic_vega_vs_sigma
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "lines.linewidth": 2.0,
    "axes.grid": True,
    "grid.alpha": 0.3,
})
from time import perf_counter

# ------- CONVERGENCE -------
# Convergencce analysis (time vs error) for all methods graphed on one plot 
# Each method is used - Final graphs might take a while. Please use individual convergence functions for experiments and confirmation if general one is too slow
# Each method's discretization - especially Monte Carlo - has been reduced as much as possible to allow for reasonable runtime
def convergence_all_methods(S, K, T, r, sigma, option_type, N_steps_mc, N_paths_list_mc, N_list_fourier, n_space_list_cn):
    """
    Run convergence analysis for all four methods and plot error vs wall-clock time
    on a single log-log figure with power-law fits.

    Each method's discretisation parameter is swept independently:
      - Monte Carlo : N_paths_list_mc paths (N_steps_mc steps per path)
      - Crank–Nicolson : n_space_list_cn spatial nodes (N coupled to M)
      - Fourier Spectral : N_list_fourier Fourier modes
      - Binomial : N from 10 to 300 steps (hardcoded in binomial_convergence_analysis)

    Warning: the full sweep can be slow; reduce list sizes for quick experiments.
    """
    # Equalize S_0 to S for all methods
    S_0 = S0 = S
    #Each convergence function produces arrays in the form (number of steps/paths, time, error)
    mc_N_paths_list, mc_times, mc_errors, mc_estimates = mc_convergence_analysis(S_0, K, T, r, sigma, N_steps_mc, N_paths_list_mc, repeats=2, warmup=True)
    M_out, N_out, CN_times, CN_errors, CN_estimates = cn_convergence_analysis(option_type, S0, K, T, r, sigma, n_space_list_cn, n_time_rule=lambda M: int(1.5*M), repeats=10,warmup=True, S_min=None, S_max=None)
    fourier_N_list, fourier_times, fourier_errors, fourier_estimates = fourier_convergence_analysis(S0, K, T, r, sigma, N_list_fourier, xmin=None, xmax=None, method="exact", repeats=10, warmup=True)
    binomial_N_list, binomial_times, binomial_errors, binomial_estimates = binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=300,
                                  repeats=5, warmup=True)
    
    '''Fitting All methods'''
    """Graphing Convergence Results for All Methods"""
    plt.figure(figsize=(8, 6))

    # scatter points
    plt.loglog(binomial_times, binomial_errors, '.', color='red', label='Binomial')
    plt.loglog(mc_times, mc_errors, '.', color='blue', label='Monte Carlo')
    plt.loglog(CN_times, CN_errors, '.', color='orange', label='Crank–Nicolson')
    plt.loglog(fourier_times, fourier_errors, '.', color='green', label='Fourier Spectral')

    # ---- Binomial fit ----
    a_b, b_b = loglog_fit(binomial_times, binomial_errors, frac_tail=0.6)
    t_fit = np.logspace(np.log10(min(binomial_times)), np.log10(max(binomial_times)), 200)
    plt.loglog(t_fit, np.exp(a_b) * t_fit**b_b, '-', color='red', alpha=0.7,
            label=f'Binomial fit: slope = {b_b:.2f}t')

    # ---- Monte Carlo fit ----
    a_mc, b_mc = loglog_fit(mc_times, mc_errors, frac_tail=0.5)
    t_fit = np.logspace(np.log10(min(mc_times)), np.log10(max(mc_times)), 200)
    plt.loglog(t_fit, np.exp(a_mc) * t_fit**b_mc, '-', color='blue', alpha=0.7,
            label=f'MC fit: slope = {b_mc:.2f}t')

    # ---- Crank-Nicolson fit ----
    # ---- Crank–Nicolson: connect dots (no fit) ----

    a_cn, b_cn = loglog_fit(CN_times, CN_errors, frac_tail=0.5)
    t_fit = np.logspace(np.log10(min(CN_times)), np.log10(max(CN_times)), 200)
    plt.loglog(t_fit, np.exp(a_cn) * t_fit**b_cn, '-', color='orange', alpha=0.7,
            label=f'CN fit: slope = {b_cn:.2f}t')
    '''
    cn_t = np.asarray(CN_times, dtype=float)
    cn_e = np.asarray(CN_errors, dtype=float)

    mask = (cn_t > 0) & (cn_e > 0) & np.isfinite(cn_t) & np.isfinite(cn_e)
    cn_t, cn_e = cn_t[mask], cn_e[mask]

    idx = np.argsort(cn_t)
    cn_t, cn_e = cn_t[idx], cn_e[idx]

    plt.loglog(
        cn_t, cn_e,
        '.-',
        color='orange',
        linewidth=1.4,
        markersize=7,
        label='Crank–Nicolson'
    )
'''
    # ---- Fourier: connect dots  ----
    f_t = np.asarray(fourier_times, dtype=float)
    f_e = np.asarray(fourier_errors, dtype=float)

    mask = (f_t > 0) & (f_e > 0) & np.isfinite(f_t) & np.isfinite(f_e)
    f_t, f_e = f_t[mask], f_e[mask]

    idx = np.argsort(f_t)
    f_t, f_e = f_t[idx], f_e[idx]

    plt.loglog(
        f_t, f_e,
        '.-',
        color='green',
        linewidth=1.4,
        markersize=7,
        label='Fourier Spectral'
    )

    plt.xlabel('Computation Time (s)')
    plt.ylabel('Absolute Error')
    plt.title('Error vs Computation Time')
    plt.legend(frameon=False)
    plt.grid(True, which='both', alpha=0.25)
    plt.tight_layout()
    plt.show()

def loglog_fit(times, errors, frac_tail=0.5):
    """
    Fit log(error) = a + b log(time) using the last frac_tail of points.
    Returns (a, b).
    """
    times = np.asarray(times)
    errors = np.asarray(errors)

    mask = (times > 0) & (errors > 0) & np.isfinite(times) & np.isfinite(errors)
    #times, errors = times[mask], errors[mask]

    n0 = int(len(times) * (1 - frac_tail))
    log_t = np.log(times)
    log_e = np.log(errors)

    b, a = np.polyfit(log_t, log_e, 1)
    return a, b
#Graphing Convergence Results for All Methods

# ------- Gamma with Respect to Stock Price S for All Methods -------


def _dense_S_grid_near_K(K, n_outer=200, n_inner=400):
    """Create S grid [0.5K,1.5K] with higher density near K."""
    left = np.linspace(0.5 * K, 0.9 * K, n_outer, endpoint=False)
    mid = np.linspace(0.9 * K, 1.1 * K, n_inner, endpoint=False)
    right = np.linspace(1.1 * K, 1.5 * K, n_outer)
    S_grid = np.unique(np.concatenate([left, mid, right]))
    return S_grid


def plot_gamma_vs_S_all_methods(K, r, sigma, T_short, T_base,
                                option_type='call',
                                # spatial parameters for PDE/tree methods
                                S_min_factor=0.5, S_max_factor=1.5,
                                cn_n_space=600, cn_n_time=None,
                                binomial_N_fine=300,
                                fourier_N=4096,
                                # Monte-Carlo params
                                mc_N_steps=252, mc_N_paths=500,
                                S_grid_override=None,
                                show=True):
    """Plot Gamma vs S for multiple methods at two maturities (short and base).

    The function queries each numerical method for its gamma curve (or
    computes finite-difference estimates) and draws two panels: short T and
    base T. Uses a dense S-grid near strike for MC and analytic curves; PDE
    and spectral methods provide their own grids which are plotted too.
    """
    # prepare S grid (simple sparse sampling near K by default,
    # but allow caller to override with `S_grid_override`)
    if S_grid_override is not None:
        S_grid_dense = np.unique(np.asarray(S_grid_override).flatten())
    else:
        # coarse 0.1*K spacing outside the immediate K-neighborhood,
        # finer 0.05*K spacing within +/-0.05*K of K
        left = np.arange(0.5 * K, 0.95 * K, 0.1 * K)
        mid = np.arange(0.95 * K, 1.05 * K + 1e-12, 0.05 * K)
        right = np.arange(1.05 * K, 1.5 * K + 1e-12, 0.1 * K)
        S_grid_dense = np.unique(np.concatenate([left, mid, right]))

    T_list = [T_short, T_base]
    figs = []
    axes_list = []

    # analytic dense grid (smooth analytic curve)
    analytic_S = np.linspace(0.5 * K, 1.5 * K, 400)
    for T in T_list:
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))

        # Analytical (BSM) gamma on a smooth dense grid
        delta_a_dense, gamma_a_dense, vega_a_dense, *_ = bsm_greeks(analytic_S, K, T, r, sigma)
        ax.plot(analytic_S, gamma_a_dense, '--', color='black', label='BSM analytic (smooth)')

        # Monte Carlo (compute gamma curve on same dense grid;
        # may be noisy for small N_paths)
        try:
            d_mc, g_mc = mc_delta_gamma_curve(S_grid_dense, K, T, r, sigma, mc_N_steps, mc_N_paths, dS=1.0, base_seed=1234)
            ax.plot(S_grid_dense, g_mc, 'o', color='C0', alpha=0.8, label=f'MC (N={mc_N_paths})')
        except Exception:
            ax.text(0.02, 0.95, 'MC failed', transform=ax.transAxes)

        # Fourier Spectral (stable) - get filtered interior grid
        try:
            S_f, d_f, g_f, v_f = spectral_call_greeks_vs_S_stable(K, r, sigma, T, fourier_N,
                                                                   S_plot_min=0.5*K, S_plot_max=1.5*K,
                                                                   margin=2.0, crop_frac=0.12,
                                                                   method='exact', vol_bump=1e-3,
                                                                   filter_alpha=48.0, filter_p=8)
            ax.plot(S_f, g_f, '-', color='C2', label=f'Fourier (N={fourier_N})')
        except Exception:
            ax.text(0.02, 0.90, 'Fourier failed', transform=ax.transAxes)

        # Crank-Nicolson: compute CN price grid at t=0 then finite-difference gamma
        try:
            if cn_n_time is None:
                cn_n_time = int(1.5 * cn_n_space)
            S_cn, V0 = cn_price_t0_curve(option_type, K, T, r, sigma, cn_n_space, cn_n_time, S_min=0.5*K, S_max=1.5*K)
            d_cn, g_cn = greeks_from_price_curve(S_cn, V0)
            ax.plot(S_cn, g_cn, '-', color='C1', label=f'CN (M={cn_n_space})')
        except Exception:
            ax.text(0.02, 0.85, 'CN failed', transform=ax.transAxes)

        # Binomial (fine grid)
        try:
            S_bc, d_bc, g_bc, v_bc, S_bf, d_bf, g_bf, v_bf = binomial_greeks_arrays_vs_S(
                0.5*K, 1.5*K, K, T, r, sigma, N_coarse=100, N_fine=binomial_N_fine, option_type=option_type
            )
            ax.plot(S_bf, g_bf, '-', color='C3', label=f'Binomial (N={binomial_N_fine})')
        except Exception:
            ax.text(0.02, 0.80, 'Binomial failed', transform=ax.transAxes)

        ax.set_xlim(0.5 * K, 1.5 * K)
        ax.set_xlabel('S')
        ax.set_ylabel('Gamma')
        title = f'Gamma vs S, T={T:.5f}' if T < 0.1 else f'Gamma vs S, T={T:g}'
        ax.set_title(title)
        ax.axvline(K, color='gray', linestyle=':', linewidth=1.0)
        ax.legend(frameon=False)
        ax.grid(True, which='both', alpha=0.25)

        figs.append(fig)
        axes_list.append(ax)

    if show:
        for fig in figs:
            try:
                fig.tight_layout()
            except Exception:
                pass
        plt.show()
    return figs, axes_list


def plot_dVdS_vs_S_all_methods(K, r, sigma, T_short, T_base,
                                option_type='call',
                                cn_n_space=600, cn_n_time=None,
                                binomial_N_fine=300,
                                fourier_N=4096,
                                mc_N_steps=252, mc_N_paths=500,
                                S_grid_override=None,
                                show=True):
    """Plot dV/dS (Delta) vs S for multiple methods at two maturities.

    Analytic delta is plotted on a smooth dense grid; MC delta uses the
    (possibly sparse) `S_grid_override` or the default sparse grid.
    Returns list of figures and axes for the two maturities.
    """
    # prepare S grid (sparse for MC) or accept override
    if S_grid_override is not None:
        S_grid_sparse = np.unique(np.asarray(S_grid_override).flatten())
    else:
        left = np.arange(0.5 * K, 0.95 * K, 0.1 * K)
        mid = np.arange(0.95 * K, 1.05 * K + 1e-12, 0.05 * K)
        right = np.arange(1.05 * K, 1.5 * K + 1e-12, 0.1 * K)
        S_grid_sparse = np.unique(np.concatenate([left, mid, right]))

    analytic_S = np.linspace(0.5 * K, 1.5 * K, 400)
    T_list = [T_short, T_base]
    figs = []
    axes_list = []

    for T in T_list:
        fig, ax = plt.subplots(1, 1, figsize=(7, 6))

        # analytic delta smooth
        delta_a_dense, _, _ = bsm_greeks(analytic_S, K, T, r, sigma)[:3]
        ax.plot(analytic_S, delta_a_dense, '--', color='black', label='BSM analytic (smooth)')

        # MC delta on sparse grid
        try:
            d_mc, g_mc = mc_delta_gamma_curve(S_grid_sparse, K, T, r, sigma, mc_N_steps, mc_N_paths, dS=1.0, base_seed=1234)
            ax.plot(S_grid_sparse, d_mc, 'o', color='C0', alpha=0.8, label=f'MC delta (N={mc_N_paths})')
        except Exception:
            ax.text(0.02, 0.95, 'MC failed', transform=ax.transAxes)

        # Fourier spectral delta
        try:
            S_f, d_f, g_f, v_f = spectral_call_greeks_vs_S_stable(K, r, sigma, T, fourier_N,
                                                                   S_plot_min=0.5*K, S_plot_max=1.5*K,
                                                                   margin=2.0, crop_frac=0.12,
                                                                   method='exact', vol_bump=1e-3,
                                                                   filter_alpha=48.0, filter_p=8)
            ax.plot(S_f, d_f, '-', color='C2', label=f'Fourier (N={fourier_N})')
        except Exception:
            ax.text(0.02, 0.90, 'Fourier failed', transform=ax.transAxes)

        # CN delta
        try:
            if cn_n_time is None:
                cn_n_time = int(1.5 * cn_n_space)
            S_cn, V0 = cn_price_t0_curve(option_type, K, T, r, sigma, cn_n_space, cn_n_time, S_min=0.5*K, S_max=1.5*K)
            d_cn, g_cn = greeks_from_price_curve(S_cn, V0)
            ax.plot(S_cn, d_cn, '-', color='C1', label=f'CN (M={cn_n_space})')
        except Exception:
            ax.text(0.02, 0.85, 'CN failed', transform=ax.transAxes)

        # Binomial delta
        try:
            S_bc, d_bc, g_bc, v_bc, S_bf, d_bf, g_bf, v_bf = binomial_greeks_arrays_vs_S(
                0.5*K, 1.5*K, K, T, r, sigma, N_coarse=100, N_fine=binomial_N_fine, option_type=option_type
            )
            ax.plot(S_bf, d_bf, '-', color='C3', label=f'Binomial (N={binomial_N_fine})')
        except Exception:
            ax.text(0.02, 0.80, 'Binomial failed', transform=ax.transAxes)

        ax.set_xlim(0.5 * K, 1.5 * K)
        ax.set_xlabel('S')
        ax.set_ylabel('Delta (dV/dS)')
        title = f'Delta vs S, T={T:.5f}' if T < 0.1 else f'Delta vs S, T={T:g}'
        ax.set_title(title)
        ax.axvline(K, color='gray', linestyle=':', linewidth=1.0)
        ax.legend(frameon=False)
        ax.grid(True, which='both', alpha=0.25)

        figs.append(fig)
        axes_list.append(ax)

    if show:
        for fig in figs:
            try:
                fig.tight_layout()
            except Exception:
                pass
        plt.show()
    return figs, axes_list


def plot_vega_vs_sigma_all_methods(K, r, S_points=(None,), T=1.0,
                                   sigma_min=0.05, sigma_max=1.5, n_sigma=60,
                                   # numerical parameters
                                   mc_N_steps=252, mc_N_paths=500,
                                   binomial_N=300,
                                   cn_n_space=300, cn_n_time=None,
                                   option_type='call',
                                   fourier_N=2048,
                                   show=True):
    """Plot Vega(σ) for several methods at specified S points (e.g. ATM and one OTM).

    Creates one matplotlib figure per S point (so each window contains a
    single graph). Returns lists of figures and axes: (figs, axes_list).
    """
    sigma_grid = np.linspace(sigma_min, sigma_max, n_sigma)
    S_points = list(S_points)
    # default S_points: ATM and one OTM
    if S_points == [None]:
        S_points = [K, 0.8 * K]

    figs = []
    axes_list = []

    # Analytical vega via analytic_vega_vs_sigma (vectorized)
    for S0 in S_points:
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))

        analytic_vegas = analytic_vega_vs_sigma(S0, K, T, r, sigma_grid)
        ax.plot(sigma_grid, analytic_vegas, '--', color='black', label='BSM analytic')

        # Monte Carlo: bump-and-reprice implemented in mc_vega
        mc_vals = []
        for s in sigma_grid:
            try:
                v = mc_vega(S0, K, T, r, s, mc_N_steps, mc_N_paths, dSigma=0.01, seed=1234)
            except Exception:
                v = np.nan
            mc_vals.append(v)
        ax.plot(sigma_grid, mc_vals, '.', color='C0', alpha=0.6, label=f'MC (N={mc_N_paths})')

        # Binomial: use binomial_vega which returns vega for a single S
        bin_vals = []
        for s in sigma_grid:
            try:
                v = binomial_vega(S0, K, r, s, T, binomial_N, option_type='call', vol_bump=1e-3)
            except Exception:
                v = np.nan
            bin_vals.append(v)
        ax.plot(sigma_grid, bin_vals, '-', color='C3', label=f'Binomial (N={binomial_N})')

        # Crank-Nicolson: bump-and-reprice by recomputing CN grid
        cn_vals = []
        for s in sigma_grid:
            try:
                if cn_n_time is None:
                    cn_n_time = int(1.5 * cn_n_space)
                S_cn_up, V0_up = cn_price_t0_curve(option_type, K, T, r, s + 1e-4, cn_n_space, cn_n_time, S_min=0.5*K, S_max=1.5*K)
                S_cn_dn, V0_dn = cn_price_t0_curve(option_type, K, T, r, s - 1e-4, cn_n_space, cn_n_time, S_min=0.5*K, S_max=1.5*K)
                # interpolate price at S0 and compute vega
                p_up = np.interp(S0, S_cn_up, V0_up)
                p_dn = np.interp(S0, S_cn_dn, V0_dn)
                v = (p_up - p_dn) / (2.0 * 1e-4)
            except Exception:
                v = np.nan
            cn_vals.append(v)
        ax.plot(sigma_grid, cn_vals, '-', color='C1', label=f'CN (M={cn_n_space})')

        # Fourier: compute spectral solution and interpolate vega at S0
        fourier_vals = []
        for s in sigma_grid:
            try:
                S_f, d_f, g_f, v_f = spectral_call_greeks_vs_S_stable(K, r, s, T, fourier_N,
                                                                       S_plot_min=0.5*K, S_plot_max=1.5*K,
                                                                       margin=2.0, crop_frac=0.12,
                                                                       method='exact', vol_bump=1e-3,
                                                                       filter_alpha=48.0, filter_p=8)
                v = float(np.interp(S0, S_f, v_f))
            except Exception:
                v = np.nan
            fourier_vals.append(v)
        ax.plot(sigma_grid, fourier_vals, '-', color='C2', label=f'Fourier (N={fourier_N})')

        ax.set_xlabel('Volatility (sigma)')
        ax.set_ylabel('Vega (per unit vol)')
        ax.set_title(f'Vega vs sigma at S={S0:.3g} (T={T})')
        ax.legend(frameon=False)
        ax.grid(True, which='both', alpha=0.25)

        figs.append(fig)
        axes_list.append(ax)

    if show:
        for fig in figs:
            try:
                fig.tight_layout()
            except Exception:
                pass
        plt.show()
    return figs, axes_list


# ------- Vega with Respect to Volatility Sigma for All Methods -------



# ------- 

if __name__ == "__main__":
    # Parameters For Convergence Analysis
    S = 100
    K = 100
    T = 1
    r = 0.05
    sigma = 0.2
    
    option_type = 'call'
    N_paths_list_mc = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]
    N_list_fourier = [2**7, 2**8, 2**9, 2**10, 2**11, 2**12, 2**13, 2**14, 2**15, 2**16, 2**17]
    N_steps_mc = 252
    n_space_list_cn = [5, 10, 25, 50, 80, 120, 180, 250, 350, 500, 100]
    '''#
    # 1) 
    # Gamma vs S for all methods at two maturities
    plot_gamma_vs_S_all_methods(
        K=K,
        r=r,
        sigma=sigma,
        T_short=1.0/52.0,
        T_base=1.0,
        option_type=option_type,
        cn_n_space=300,
        binomial_N_fine=300,
        fourier_N=2048,
        mc_N_steps=N_steps_mc,
        mc_N_paths=500,  # reduced for quick example
        S_grid_override=S_grid_override,
        show=True,
    )

    # Cheeky dv/ds (Delta) plots for the two maturities
    plot_dVdS_vs_S_all_methods(
        K=K,
        r=r,
        sigma=sigma,
        T_short=1.0/52.0,
        T_base=1.0,
        option_type=option_type,
        cn_n_space=300,
        binomial_N_fine=300,
        fourier_N=2048,
        mc_N_steps=N_steps_mc,
        mc_N_paths=500,
        S_grid_override=S_grid_override,
        show=True,
    )
'''
    # 2) Vega vs sigma at ATM (S=K) and OTM (S=0.8K)
    plot_vega_vs_sigma_all_methods(
        K=K,
        r=r,
        S_points=(K, 0.8 * K),
        T=1.0,
        sigma_min=0.05,
        sigma_max=1.5,
        n_sigma=60,
        mc_N_steps=N_steps_mc,
        mc_N_paths=500,  
        binomial_N=300,
        cn_n_space=200,
        fourier_N=2048,
        show=True,
    )

    # --- End examples; the full convergence sweep is below ---
    #convergence_all_methods(S, K, T, r, sigma, option_type, N_steps_mc, N_paths_list_mc, N_list_fourier, n_space_list_cn)