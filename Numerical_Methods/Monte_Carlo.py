import numpy as np 
import matplotlib.pyplot as plt
from scipy.stats import norm
from time import perf_counter

#### ADDDDD HISTOGRAM 
#BSM inputs 
S_0 = 100 #Current Stock Price
K = 110 #Strike Price 
T = 1 #Time to Maturity, in years 

r = 0.03 #risk-free interest rate 
sigma = 0.8 #volatility of the stock, annualized 
N_steps = 252 # number of steps 
N_paths = 10000 # number of runs
paths_graphed = 10000 #number of price paths graphed 


#Monte-Carlo simulation of the stock price based on the BSM assumptions
def simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed):
    dt = T/N_steps #step size
    S = np.zeros((N_paths, N_steps)) #[paths, time]
    S[:, 0] = S_0

    for t in range(0, N_steps-1):
        Z = np.random.normal(loc=0.0, scale=1.0, size=N_paths)
        S[:, t+1] = S[:, t] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    
    S_graph = S[:paths_graphed, :]
    S_final = S[:, N_steps-1]
    return S, S_graph, S_final

#Simulation of the Stock Price 
S_simulated, S_graphed, S_final_simulated = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed)
print(f"mean price: {np.mean(S_final_simulated)}")
#
#Option Payoff Computation
def european_option_price_mc(S_final, K):
    call_payoff = np.maximum(S_final - K, 0)
    put_payoff = np.maximum(K - S_final, 0)
    call_price = np.mean(call_payoff) * np.exp(-r*T) #rate adjusted mean payoff from all paths for a call
    put_price = np.mean(put_payoff) * np.exp(-r*T)  #rate adjusted mean payoff from all paths for a put

    num_call_ITM = np.sum(S_final > K)
    call_ITM_factor = num_call_ITM/len(S_final)
    num_put_ITM = np.sum(S_final < K)
    put_ITM_factor = num_put_ITM/len(S_final)

    return call_price, put_price, call_ITM_factor, put_ITM_factor

mc_call_price, mc_put_price, call_fraction, put_fraction = european_option_price_mc(S_final_simulated, K)

print(f"Monte-Carlo Call Price: {mc_call_price}")
print(f"Monte-Carlo Put Price: {mc_put_price}")
print(f"Fraction of Call Options In-The-Money: {call_fraction*100:.2f}%")
print(f"Fraction of Put Options In-The-Money: {put_fraction*100:.2f}%")

#Price Paths Plot
plt.figure(figsize=(10, 6))
plt.plot(S_graphed.T, color='blue', alpha=0.1)  # Transpose to plot each simulation
plt.title('Monte Carlo Simulation of Stock Price Movement')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.show()


# ------------------ CONVERGENCE ANALYSIS ------------------
# Analytical BSM Call Price for Comparison
def bsm_call_price(S, K, T, r, sigma):
    """Analytical Black-Scholes-Merton Call Price"""
    d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

C_true = bsm_call_price(S_0, K, T, r, sigma)
print(f"Analytical BSM Call Price: {C_true}")
# List of different numbers of paths to test convergence

N_paths_list = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]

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
    C_true = bsm_call_price(S_0, K, T, r, sigma)

    # Warmup to reduce first-run effects
    if warmup:
        _ = simulate_stock_price(S_0, T, 200, max(5, N_steps), r, sigma, paths_graphed=0)
        _ = european_option_price_mc(np.array([S_0]), K)

    times = []
    errors = []
    estimates = []

    for N_paths in N_paths_list:
        run_times = []
        run_estimates = []

        for _ in range(repeats):
            t0 = perf_counter()

            _, _, S_final = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed=0)
            mc_call_price, _, _, _ = european_option_price_mc(S_final, K)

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



#-----------------Graphing Convergence Results-----------------

N_paths_list_computed, times, errors, estimates = mc_convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list)
print(f"N_paths: {N_paths_list_computed}", f"Times: {times}", f"Errors: {errors}", f"Estimates: {estimates}")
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
plt.plot(N_paths_list, estimates, marker='o', label='MC Estimate')
plt.axhline(y=C_true, color='r', linestyle='--', label='Analytical BSM Price')
plt.xscale('log')      
plt.xlabel('Number of Monte Carlo Paths')
plt.ylabel('Call Price Estimate')
plt.title('Monte Carlo Call Price Estimate vs Analytical BSM Price')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()

#------------------Graphing V(s,t) Plots and Greeks------------------
