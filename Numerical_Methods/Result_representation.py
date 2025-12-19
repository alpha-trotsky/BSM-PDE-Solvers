# ------- IMPORTS -------
# Importing necessary modules from respective numerical methods to compute and compare results
from Binomial_trees import binomial_tree, binomial_convergence_analysis
from Crank_Nicolson import crank_nicolson, CN_convergence_analysis
from Monte_Carlo import monte_carlo, mc_convergence_analysis
from Fourier_Spectral_Method import spectral_black_scholes_call, spectral_black_scholes_put, Fourier_convergence_analysis
from Analytical_bsm import bsm_call_price, bsm_put_price
import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

# ------- CONVERGENCE -------
# Convergencce analysis (time vs error) for all methods graphed on one plot 
# Setup of parameteres 

def convergence_all_methods(S, K, T, r, sigma, option_type, N_steps, N_paths_list):
    # Equalize S_0 to S for all methods
    S_0 = S
    #Each convergence function produces arrays in the form (number of steps/paths, time, error)
    mc_convergence = mc_convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list)
    crank_nicolson_convergence = CN_convergence_analysis(S, K, T, r, sigma, option_type)
    fourier_convergence = Fourier_convergence_analysis(S, K, T, r, sigma, option_type)
    binomial_convergence = binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=200)
    return

#Graphing Convergence Results for All Methods
def graph_convergence_all_methods():

    return
# ------- Comparison to Analytical -------


# ------- V(s,t) Plots --------


# ------- 

if __name__ == "__main__":
    # Parameters For Convergence Analysis
    S = 100
    K = 100
    T = 1
    r = 0.03
    sigma = 0.5
    option_type = 'call'
    N_paths = [100, 500, 1000, 5000, 10000, 50000, 100000]
    convergence_all_methods(S, K, T, r, sigma, option_type)