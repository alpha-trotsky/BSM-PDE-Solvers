# ------- IMPORTS -------
# Importing necessary modules from respective numerical methods to compute and compare results
from Binomial_trees import binomial_tree, binomial_convergence_analysis
from Crank_Nicolson import cn_convergence_analysis
from Monte_Carlo import mc_convergence_analysis
from Fourier_Spectral_Method import fourier_convergence_analysis
from Analytical_bsm import bsm_call_price, bsm_put_price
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

# ------- Comparison to Analytical -------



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
    convergence_all_methods(S, K, T, r, sigma, option_type, N_steps_mc, N_paths_list_mc, N_list_fourier, n_space_list_cn)